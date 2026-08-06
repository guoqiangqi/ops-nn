#include <iostream>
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

bool SetConvAttrs(GNode &node);

class DynamicInputPatternPass : public PatternFusionPass {
public:
    int32_t meetCount {0};

protected:
    std::vector<PatternUniqPtr> Patterns() override
    {
        EsGraphBuilder builder("f12_dynamic_input_pattern");
        auto inputs = builder.CreateInputs<3>();
        Graph *graph = builder.GetCGraphBuilder()->GetGraph();
        GNode conv = BuildConv2D(graph, "pattern_conv");
        GNode add = BuildAdd(graph, "pattern_add");
        if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[0].GetProducer(),
                inputs[0].GetProducerOutIndex(), conv, 0) != ge::GRAPH_SUCCESS ||
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[1].GetProducer(),
                inputs[1].GetProducerOutIndex(), conv, 1) != ge::GRAPH_SUCCESS ||
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, add, 0) != ge::GRAPH_SUCCESS ||
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[2].GetProducer(),
                inputs[2].GetProducerOutIndex(), add, 1) != ge::GRAPH_SUCCESS) {
            return {};
        }
        auto output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(add, 0));
        auto patternGraph = builder.BuildAndReset({output});
        if (patternGraph == nullptr) {
            return {};
        }
        std::vector<PatternUniqPtr> patterns;
        patterns.emplace_back(std::make_unique<Pattern>(std::move(*patternGraph)));
        return patterns;
    }

    bool MeetRequirements(const std::unique_ptr<MatchResult> &) override
    {
        ++meetCount;
        return true;
    }

    GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &) override
    {
        return nullptr;
    }
};

struct PatternResult {
    bool sourceBuilt {false};
    ge::Status status {ge::GRAPH_FAILED};
    int32_t meetCount {0};
};

PatternResult ProbeDynamicInputPattern()
{
    EsGraphBuilder builder("f12_dynamic_input_source");
    const auto xDesc = Desc({-1, 8, 8, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto filterDesc = Desc({8, 1, 1, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto biasDesc = Desc({8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    const auto outputDesc = Desc({1, 8, 8, 8}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", filterDesc.GetDataType(), filterDesc.GetFormat(),
        filterDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(),
        biasDesc.GetShape().GetDims());
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv2D(graph, "conv");
    GNode add = BuildAdd(graph, "add");
    const bool configured = SetConvAttrs(conv) &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, add, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), add, 1) == ge::GRAPH_SUCCESS &&
        conv.UpdateInputDesc(0, xDesc) == ge::GRAPH_SUCCESS &&
        conv.UpdateInputDesc(1, filterDesc) == ge::GRAPH_SUCCESS &&
        conv.UpdateOutputDesc(0, outputDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateInputDesc(0, outputDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateInputDesc(1, biasDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateOutputDesc(0, outputDesc) == ge::GRAPH_SUCCESS;
    if (!configured) {
        return {};
    }
    auto output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(add, 0));
    auto built = builder.BuildAndReset({output});
    if (built == nullptr) {
        return {};
    }
    ge::GraphPtr source(std::move(built));
    DynamicInputPatternPass pass;
    ge::CustomPassContext context;
    context.SetPassName("F12DynamicInputPatternPass");
    const auto status = pass.Run(source, context);
    return {true, status, pass.meetCount};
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

bool SetConv3DAttrs(GNode &node)
{
    auto strides = std::vector<int64_t>{1, 1, 1, 1, 1};
    auto pads = std::vector<int64_t>{0, 0, 0, 0, 0, 0};
    auto format = AscendString("NCDHW");
    return node.SetAttr(AscendString("strides"), strides) == ge::GRAPH_SUCCESS &&
        node.SetAttr(AscendString("pads"), pads) == ge::GRAPH_SUCCESS &&
        node.SetAttr(AscendString("data_format"), format) == ge::GRAPH_SUCCESS;
}

struct Result {
    bool built {false};
    ge::Status inferStatus {ge::GRAPH_FAILED};
    std::vector<int64_t> outputShape;
};

Result BuildAndInfer(const TensorDesc &xDesc, const TensorDesc &filterDesc,
                     const TensorDesc &biasDesc, const TensorDesc &outputDesc,
                     const TensorDesc *offsetDesc = nullptr)
{
    EsGraphBuilder builder("f12_static_desc_usage");
    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", filterDesc.GetDataType(), filterDesc.GetFormat(), filterDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(), biasDesc.GetShape().GetDims());
    EsTensorHolder offset;
    if (offsetDesc != nullptr) {
        offset = builder.CreateInput(3, "offset_w", offsetDesc->GetDataType(), offsetDesc->GetFormat(),
                                     offsetDesc->GetShape().GetDims());
    }
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv2D(graph, "replacement_conv");
    const bool configured = SetConvAttrs(conv) &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), conv, 2) == ge::GRAPH_SUCCESS &&
        (offsetDesc == nullptr || ge::es::AddEdgeAndUpdatePeerDesc(*graph, *offset.GetProducer(), offset.GetProducerOutIndex(), conv, 3) == ge::GRAPH_SUCCESS) &&
        conv.UpdateInputDesc(0, xDesc) == ge::GRAPH_SUCCESS &&
        conv.UpdateInputDesc(1, filterDesc) == ge::GRAPH_SUCCESS &&
        conv.UpdateInputDesc(2, biasDesc) == ge::GRAPH_SUCCESS &&
        (offsetDesc == nullptr || conv.UpdateInputDesc(3, *offsetDesc) == ge::GRAPH_SUCCESS) &&
        conv.UpdateOutputDesc(0, outputDesc) == ge::GRAPH_SUCCESS;
    if (!configured) {
        return {};
    }
    const auto output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, 0));
    auto built = builder.BuildAndReset({output});
    if (built == nullptr) {
        return {};
    }
    std::vector<Shape> replacementInputShapes = {xDesc.GetShape(), filterDesc.GetShape(), biasDesc.GetShape()};
    if (offsetDesc != nullptr) {
        replacementInputShapes.emplace_back(offsetDesc->GetShape());
    }
    const auto inferStatus = ge::GeUtils::InferShape(*built, replacementInputShapes);
    std::vector<int64_t> inferredOutput;
    for (const auto &node : built->GetAllNodes()) {
        AscendString type;
        if (node.GetType(type) == ge::GRAPH_SUCCESS && type == "Conv2D") {
            TensorDesc actual;
            if (node.GetOutputDesc(0, actual) == ge::GRAPH_SUCCESS) {
                inferredOutput = actual.GetShape().GetDims();
            }
            break;
        }
    }
    return {true, inferStatus, inferredOutput};
}

void Print(const char *name, const Result &result)
{
    std::cout << name << ": built=" << (result.built ? "true" : "false")
              << ", inferStatus=" << result.inferStatus << ", outputShape=";
    std::cout << "[";
    for (size_t index = 0; index < result.outputShape.size(); ++index) {
        if (index != 0U) {
            std::cout << ",";
        }
        std::cout << result.outputShape[index];
    }
    std::cout << "]" << std::endl;
}

Result BuildRDoubleWithDynamicOutput()
{
    EsGraphBuilder builder("f12_r_dynamic_output");
    const auto xDesc = Desc({1, 4, 8, 8, 8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    const auto filterDesc = Desc({4, 4, 1, 1, 1}, Format::FORMAT_NCDHW, DataType::DT_FLOAT);
    const auto biasDesc = Desc({4}, Format::FORMAT_ND, DataType::DT_FLOAT);
    const auto shapeDesc = Desc({5}, Format::FORMAT_ND, DataType::DT_INT64);
    const auto convOutputDesc = Desc({1, 4, 8, 8, 8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    const auto dynamicReshapeOutputDesc = Desc({-1, 4, 8, 8, 8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", filterDesc.GetDataType(), filterDesc.GetFormat(), filterDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(), biasDesc.GetShape().GetDims());
    auto shape = builder.CreateInput(3, "shape", shapeDesc.GetDataType(), shapeDesc.GetFormat(), shapeDesc.GetShape().GetDims());
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv3D(graph, "conv3d");
    GNode reshape = BuildReshape(graph, "reshape");
    GNode add = BuildAdd(graph, "add");
    const bool configured = SetConv3DAttrs(conv) &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), reshape, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshape, 1) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, add, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, reshape, 0, add, 1) == ge::GRAPH_SUCCESS &&
        conv.UpdateInputDesc(0, xDesc) == ge::GRAPH_SUCCESS &&
        conv.UpdateInputDesc(1, filterDesc) == ge::GRAPH_SUCCESS &&
        conv.UpdateOutputDesc(0, convOutputDesc) == ge::GRAPH_SUCCESS &&
        reshape.UpdateInputDesc(0, biasDesc) == ge::GRAPH_SUCCESS &&
        reshape.UpdateInputDesc(1, shapeDesc) == ge::GRAPH_SUCCESS &&
        reshape.UpdateOutputDesc(0, dynamicReshapeOutputDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateInputDesc(0, convOutputDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateInputDesc(1, dynamicReshapeOutputDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateOutputDesc(0, convOutputDesc) == ge::GRAPH_SUCCESS;
    if (!configured) {
        return {};
    }
    auto convOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, 0));
    auto reshapeOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(reshape, 0));
    auto built = builder.BuildAndReset({convOutput, reshapeOutput});
    if (built == nullptr) {
        return {};
    }
    const std::vector<Shape> inputShapes = {
        xDesc.GetShape(), filterDesc.GetShape(), biasDesc.GetShape(), shapeDesc.GetShape()
    };
    return {true, ge::GeUtils::InferShape(*built, inputShapes), dynamicReshapeOutputDesc.GetShape().GetDims()};
}
}  // namespace

int main()
{
    const auto staticX = Desc({1, 8, 8, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto dynamicBatchX = Desc({-1, 8, 8, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto dynamicSpatialX = Desc({1, -1, 8, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto staticFilter = Desc({8, 1, 1, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto dynamicFilter = Desc({8, 1, 1, -1}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto staticBias = Desc({8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    const auto dynamicBias = Desc({-1}, Format::FORMAT_ND, DataType::DT_FLOAT);
    const auto dynamicOffset = Desc({-1}, Format::FORMAT_ND, DataType::DT_INT8);
    const auto staticOutput = Desc({1, 8, 8, 8}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto dynamicOutput = Desc({-1, 8, 8, 8}, Format::FORMAT_NHWC, DataType::DT_FLOAT);

    const auto staticResult = BuildAndInfer(staticX, staticFilter, staticBias, staticOutput);
    const auto dynamicBatchResult = BuildAndInfer(dynamicBatchX, staticFilter, staticBias, dynamicOutput);
    const auto dynamicSpatialResult = BuildAndInfer(dynamicSpatialX, staticFilter, staticBias, staticOutput);
    const auto dynamicFilterResult = BuildAndInfer(staticX, dynamicFilter, staticBias, staticOutput);
    const auto dynamicBiasResult = BuildAndInfer(staticX, staticFilter, dynamicBias, staticOutput);
    const auto dynamicOffsetResult = BuildAndInfer(staticX, staticFilter, staticBias, staticOutput, &dynamicOffset);
    const auto dynamicRResult = BuildRDoubleWithDynamicOutput();
    const auto dynamicPatternResult = ProbeDynamicInputPattern();
    Print("static", staticResult);
    Print("dynamicBatchXAndOutput", dynamicBatchResult);
    Print("dynamicSpatialX", dynamicSpatialResult);
    Print("dynamicFilter", dynamicFilterResult);
    Print("dynamicBias", dynamicBiasResult);
    Print("dynamicOffset", dynamicOffsetResult);
    Print("dynamicRReshapeOutput", dynamicRResult);
    std::cout << "dynamicInputPattern: sourceBuilt=" << (dynamicPatternResult.sourceBuilt ? "true" : "false")
              << ", status=" << dynamicPatternResult.status
              << ", meetCount=" << dynamicPatternResult.meetCount << std::endl;

    const bool staticPassed = staticResult.built && staticResult.inferStatus == ge::SUCCESS;
    const bool dynamicBatchPassed = dynamicBatchResult.built && dynamicBatchResult.inferStatus == ge::SUCCESS;
    const bool dynamicSpatialPassed = dynamicSpatialResult.built && dynamicSpatialResult.inferStatus == ge::SUCCESS;
    const bool dynamicFilterPassed = dynamicFilterResult.built && dynamicFilterResult.inferStatus == ge::SUCCESS;
    const bool dynamicBiasPassed = dynamicBiasResult.built && dynamicBiasResult.inferStatus == ge::SUCCESS;
    const bool dynamicOffsetPassed = dynamicOffsetResult.built && dynamicOffsetResult.inferStatus == ge::SUCCESS;
    const bool dynamicRPassed = dynamicRResult.built && dynamicRResult.inferStatus == ge::SUCCESS;
    const bool dynamicPatternPassed = dynamicPatternResult.sourceBuilt && dynamicPatternResult.meetCount > 0;
    return (staticPassed && dynamicBatchPassed && dynamicSpatialPassed && dynamicFilterPassed && dynamicBiasPassed &&
        dynamicOffsetPassed && dynamicRPassed && dynamicPatternPassed) ? 0 : 2;
}
