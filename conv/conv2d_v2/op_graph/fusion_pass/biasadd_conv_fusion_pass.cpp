/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of
 * the CANN Open Software License Agreement Version 2.0.
 */

/*! \file biasadd_conv_fusion_pass.cpp
 *  \brief Fuse Conv + Add/BiasAdd into a Conv with a bias input.
 */
#include "biasadd_conv_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common/inc/error_util.h"
#include "compliant_node_builder.h"
#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/ge_utils.h"
#include "graph/attr_value.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {

constexpr char kPassName[] = "BiasaddConvFusionPass";
constexpr char kFixPipeIntrinsic[] = "Intrinsic_fix_pipe_l0c2out";
constexpr char kReshapeSingleOutputPattern[] =
    "BiasaddConvFusionPass_Conv3D_Add_R_single_output";
constexpr char kReshapeDualOutputPattern[] =
    "BiasaddConvFusionPass_Conv3D_Add_R_dual_output";
constexpr int32_t kConvCapture = 0;
constexpr int32_t kAddCapture = 1;
constexpr int32_t kReshapeCapture = 2;
constexpr int32_t kBiasInput = 2;

const std::vector<std::string> kConvTypes = {"Conv2D", "DepthwiseConv2D", "Conv3D"};
const std::vector<std::string> kAddTypes = {"Add", "BiasAdd"};

bool IsConstCandidate(const GNode &consumer, int32_t inputIndex)
{
    const auto source = consumer.GetInDataNodesAndPortIndexs(inputIndex).first;
    if (source == nullptr) {
        return false;
    }
    AscendString sourceType;
    source->GetType(sourceType);
    if (sourceType == "Const") {
        return true;
    }
    if (sourceType != "Data") {
        return false;
    }
    const auto parent = source->GetInDataNodesAndPortIndexs(0).first;
    if (parent != nullptr) {
        AscendString parentType;
        parent->GetType(parentType);
        return parentType == "Const";
    }
    Tensor tensor;
    const auto status = consumer.GetInputConstData(inputIndex, tensor);
    return status != GRAPH_NODE_WITHOUT_CONST_INPUT;
}

bool NormalizeConstShape(const TensorDesc &convOutputDesc, const TensorDesc &biasDesc,
    const AscendString &convType, std::vector<int64_t> &normalizedShape)
{
    const auto dims = biasDesc.GetShape().GetDims();
    if (dims.empty()) {
        return false;
    }
    if (dims.size() == 1U) {
        const auto outputDims = convOutputDesc.GetOriginShape().GetDims();
        if (convType == "Conv2D" || convType == "DepthwiseConv2D") {
            size_t channelIndex = 0U;
            if (convOutputDesc.GetOriginFormat() == FORMAT_NCHW) {
                channelIndex = 1U;
            } else if (convOutputDesc.GetOriginFormat() == FORMAT_NHWC) {
                channelIndex = 3U;
            } else if (convOutputDesc.GetOriginFormat() == FORMAT_HWCN) {
                channelIndex = 2U;
            } else {
                return false;
            }
            if (channelIndex >= outputDims.size() || dims[0] != outputDims[channelIndex]) {
                return false;
            }
        }
        normalizedShape = dims;
        return true;
    }
    int64_t oneCount = 0;
    int64_t lastNonOne = 1;
    for (const auto dim : dims) {
        if (dim == -1 || dim == -2) {
            return false;
        }
        if (dim == 1) {
            ++oneCount;
        } else {
            lastNonOne = dim;
        }
    }
    if (oneCount < 4) {
        return false;
    }
    normalizedShape = {lastNonOne};
    return true;
}

bool CheckExistingConvBias(const GNode &conv)
{
    return conv.GetInDataNodesAndPortIndexs(kBiasInput).first == nullptr;
}

bool CheckVariableBias(const GNode &addNode)
{
    const auto source = addNode.GetInDataNodesAndPortIndexs(1).first;
    FUSION_PASS_CHECK(source == nullptr, OP_LOGE(kPassName, "Get Variable bias source failed."), return false);
    AscendString sourceType;
    AscendString addType;
    source->GetType(sourceType);
    addNode.GetType(addType);
    FUSION_PASS_CHECK(sourceType != "Variable" || addType != "BiasAdd",
        OP_LOGD(kPassName, "Variable bias only supports BiasAdd, no fusion."), return false);
    return true;
}

bool CheckConstBias(const GNode &conv, const GNode &addNode, const AscendString &convType)
{
    FUSION_PASS_CHECK(!IsConstCandidate(addNode, 1),
        OP_LOGD(kPassName, "Bias is not a Const candidate, no fusion."), return false);
    Tensor tensor;
    TensorDesc convOutputDesc;
    FUSION_PASS_CHECK(addNode.GetInputConstData(1, tensor) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get Const bias data failed."), return false);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, convOutputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get Conv output desc for Const bias failed."), return false);
    std::vector<int64_t> normalizedShape;
    FUSION_PASS_CHECK(!NormalizeConstShape(convOutputDesc, tensor.GetTensorDesc(), convType, normalizedShape),
        OP_LOGD(kPassName, "Const bias shape, Cout or format does not meet fusion requirements."), return false);
    return true;
}

bool CheckPlaceholderBias(const GNode &conv, const GNode &addNode, const AscendString &convType,
    bool supportsFixPipe)
{
    const auto source = addNode.GetInDataNodesAndPortIndexs(1).first;
    FUSION_PASS_CHECK(!supportsFixPipe, OP_LOGD(kPassName, "FixPipe is not supported, no Placeholder fusion."),
        return false);
    FUSION_PASS_CHECK(convType == "Conv3D", OP_LOGD(kPassName, "Conv3D does not support Placeholder fusion."),
        return false);
    FUSION_PASS_CHECK(source == nullptr, OP_LOGE(kPassName, "Get Placeholder bias source failed."), return false);
    FUSION_PASS_CHECK(IsConstCandidate(addNode, 1),
        OP_LOGD(kPassName, "Placeholder bias is a Const candidate, no fusion."), return false);
    AscendString sourceType;
    TensorDesc desc;
    source->GetType(sourceType);
    FUSION_PASS_CHECK(sourceType != "Data",
        OP_LOGD(kPassName, "Placeholder bias is not direct Data, no fusion."), return false);
    FUSION_PASS_CHECK(source->GetOutputDesc(0, desc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get Placeholder bias output desc failed."), return false);
    const auto dims = desc.GetShape().GetDims();
    FUSION_PASS_CHECK(dims.size() != 1U,
        OP_LOGD(kPassName, "Placeholder bias rank is not one, no fusion."), return false);
    FUSION_PASS_CHECK(dims[0] == -1 || dims[0] == -2,
        OP_LOGD(kPassName, "Placeholder bias has unknown dimension, no fusion."), return false);
    return true;
}

bool CheckReshapeBias(const GNode &reshape)
{
    FUSION_PASS_CHECK(!IsConstCandidate(reshape, 0),
        OP_LOGD(kPassName, "Reshape bias is not a Const candidate, no fusion."), return false);
    FUSION_PASS_CHECK(IsConstCandidate(reshape, 1),
        OP_LOGD(kPassName, "Reshape shape is an additional Const candidate, no fusion."), return false);
    Tensor tensor;
    TensorDesc reshapeInputDesc;
    FUSION_PASS_CHECK(reshape.GetInputConstData(0, tensor) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get Reshape bias Const data failed."), return false);
    if (reshape.GetInputDesc(0, reshapeInputDesc) != GRAPH_SUCCESS ||
        reshapeInputDesc.GetShape().GetDims().empty()) {
        const auto source = reshape.GetInDataNodesAndPortIndexs(0).first;
        FUSION_PASS_CHECK(source == nullptr || source->GetOutputDesc(0, reshapeInputDesc) != GRAPH_SUCCESS,
            OP_LOGE(kPassName, "Get Reshape bias input desc failed."), return false);
    }
    const auto dims = reshapeInputDesc.GetShape().GetDims();
    TensorDesc biasOutputDesc;
    const auto biasSource = reshape.GetInDataNodesAndPortIndexs(0).first;
    FUSION_PASS_CHECK(biasSource == nullptr || biasSource->GetOutputDesc(0, biasOutputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get Reshape bias source output desc failed."), return false);
    const auto dtype = biasOutputDesc.GetDataType();
    FUSION_PASS_CHECK(dims.size() != 1U,
        OP_LOGD(kPassName, "Reshape bias rank is not one, no fusion."), return false);
    FUSION_PASS_CHECK(dtype != DT_FLOAT16 && dtype != DT_FLOAT,
        OP_LOGD(kPassName, "Reshape bias dtype is not FP16 or FP32, no fusion."), return false);
    return true;
}

bool QueryPlatform(PlatformInfo &platformInfo)
{
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        OP_LOGE(kPassName, "Get platform info failed."), return false);
    return true;
}

bool SupportsFixPipe(const PlatformInfo &platformInfo)
{
    return platformInfo.ai_core_intrinsic_dtype_map.find(kFixPipeIntrinsic) !=
        platformInfo.ai_core_intrinsic_dtype_map.end();
}

GNode BuildConvNode(Graph *graph, const char_t *type, const char_t *name)
{
    std::vector<es::CompliantNodeBuilder::IrAttrDef> attrs = {
        {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()},
        {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {"offset_x", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
        {"_op_impl_mode_enum", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
        {"padding", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {"auto_pad", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}
    };
    if (AscendString(type) != "DepthwiseConv2D") {
        attrs.push_back({"groups", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()});
    }
    return es::CompliantNodeBuilder(graph)
        .OpType(type).Name(name)
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs(std::move(attrs)).Build();
}

GNode BuildAddNode(Graph *graph, const std::string &type)
{
    if (type == "BiasAdd") {
        return es::CompliantNodeBuilder(graph)
            .OpType("BiasAdd").Name("BiasAdd_pattern")
            .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
            .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .IrDefAttrs({{"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}})
            .Build();
    }
    return es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("Add_pattern")
        .IrDefInputs({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
}

GNode BuildReshapeNode(Graph *graph, const std::string &name)
{
    return es::CompliantNodeBuilder(graph)
        .OpType("Reshape").Name(name.c_str())
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({{"axis", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"num_axes", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}}).Build();
}

es::EsTensorHolder BuildPatternConv(es::EsGraphBuilder &builder, const es::EsTensorHolder &x,
    const es::EsTensorHolder &filter, const std::string &type)
{
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    const std::string convName = type + "_pattern";
    GNode conv = BuildConvNode(graph, type.c_str(), convName.c_str());
    const bool connectedX = es::AddEdgeAndUpdatePeerDesc(
        *graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) == GRAPH_SUCCESS;
    const bool connectedFilter = es::AddEdgeAndUpdatePeerDesc(
        *graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) == GRAPH_SUCCESS;
    FUSION_PASS_CHECK(!connectedX, OP_LOGE(kPassName, "Connect x to pattern Conv failed."),
        return es::EsTensorHolder());
    FUSION_PASS_CHECK(!connectedFilter, OP_LOGE(kPassName, "Connect filter to pattern Conv failed."),
        return es::EsTensorHolder());
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, 0));
}

PatternUniqPtr MakeOrdinaryPattern(const std::string &convType, const std::string &addType)
{
    es::EsGraphBuilder builder((std::string(kPassName) + "_" + convType + "_" + addType).c_str());
    auto x = builder.CreateInput(0);
    auto filter = builder.CreateInput(1);
    auto bias = builder.CreateInput(2);
    auto convOutput = BuildPatternConv(builder, x, filter, convType);
    FUSION_PASS_CHECK_NOLOG(convOutput.GetProducer() == nullptr, return nullptr);
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode addNode = BuildAddNode(graph, addType);
    const bool connectedConv = es::AddEdgeAndUpdatePeerDesc(
        *graph, *convOutput.GetProducer(), convOutput.GetProducerOutIndex(), addNode, 0) == GRAPH_SUCCESS;
    const bool connectedBias = es::AddEdgeAndUpdatePeerDesc(
        *graph, *bias.GetProducer(), bias.GetProducerOutIndex(), addNode, 1) == GRAPH_SUCCESS;
    FUSION_PASS_CHECK(!connectedConv, OP_LOGE(kPassName, "Connect pattern Conv to Add failed."), return nullptr);
    FUSION_PASS_CHECK(!connectedBias, OP_LOGE(kPassName, "Connect bias to pattern Add failed."), return nullptr);
    auto output = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));
    auto patternGraph = builder.BuildAndReset({output});
    FUSION_PASS_CHECK(patternGraph == nullptr, OP_LOGE(kPassName, "Build ordinary pattern graph failed."),
        return nullptr);
    auto pattern = std::make_unique<Pattern>(std::move(*patternGraph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({*output.GetProducer(), 0});
    return pattern;
}

PatternUniqPtr MakeReshapePattern(bool hasDualOutputs)
{
    const std::string name = std::string(kPassName) + "_Conv3D_Add_R_" +
        (hasDualOutputs ? "dual_output" : "single_output");
    es::EsGraphBuilder builder(name.c_str());
    auto x = builder.CreateInput(0);
    auto filter = builder.CreateInput(1);
    auto bias = builder.CreateInput(2);
    auto shape = builder.CreateInput(3);
    auto convOutput = BuildPatternConv(builder, x, filter, "Conv3D");
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode reshape = BuildReshapeNode(graph, "Reshape_pattern");
    GNode addNode = BuildAddNode(graph, "Add");
    const bool connectedBias = es::AddEdgeAndUpdatePeerDesc(
        *graph, *bias.GetProducer(), bias.GetProducerOutIndex(), reshape, 0) == GRAPH_SUCCESS;
    const bool connectedShape = es::AddEdgeAndUpdatePeerDesc(
        *graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshape, 1) == GRAPH_SUCCESS;
    const bool connectedConv = es::AddEdgeAndUpdatePeerDesc(
        *graph, *convOutput.GetProducer(), convOutput.GetProducerOutIndex(), addNode, 0) == GRAPH_SUCCESS;
    const bool connectedReshape = es::AddEdgeAndUpdatePeerDesc(*graph, reshape, 0, addNode, 1) == GRAPH_SUCCESS;
    FUSION_PASS_CHECK(!connectedBias, OP_LOGE(kPassName, "Connect bias to pattern Reshape failed."), return nullptr);
    FUSION_PASS_CHECK(!connectedShape, OP_LOGE(kPassName, "Connect shape to pattern Reshape failed."), return nullptr);
    FUSION_PASS_CHECK(!connectedConv, OP_LOGE(kPassName, "Connect pattern Conv to Add failed."), return nullptr);
    FUSION_PASS_CHECK(!connectedReshape, OP_LOGE(kPassName, "Connect pattern Reshape to Add failed."),
        return nullptr);
    auto reshapeOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(reshape, 0));
    auto addOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));
    std::vector<es::EsTensorHolder> outputs = {addOutput};
    if (hasDualOutputs) {
        outputs.emplace_back(reshapeOutput);
    }
    auto patternGraph = builder.BuildAndReset(outputs);
    FUSION_PASS_CHECK(patternGraph == nullptr, OP_LOGE(kPassName, "Build Reshape pattern graph failed."),
        return nullptr);
    auto pattern = std::make_unique<Pattern>(std::move(*patternGraph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({addNode, 0});
    pattern->CaptureTensor({reshape, 0});
    return pattern;
}

bool CopyAttr(const GNode &source, GNode &target, const char *name, bool required)
{
    AttrValue value;
    const auto status = source.GetAttr(AscendString(name), value);
    if (status != GRAPH_SUCCESS) {
        if (required) {
            OP_LOGE(kPassName, "Get required attribute %s failed.", name);
        }
        return !required;
    }
    FUSION_PASS_CHECK(target.SetAttr(AscendString(name), value) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Set attribute %s failed.", name), return false);
    return true;
}

bool CopyConvAttrs(const GNode &source, GNode &target, const AscendString &convType)
{
    FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, "strides", true), return false);
    FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, "pads", true), return false);
    const std::vector<const char *> optionalAttrs = {"dilations", "data_format", "offset_x",
        "_op_impl_mode_enum", "padding", "auto_pad"};
    for (const auto *attr : optionalAttrs) {
        FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, attr, false), return false);
    }
    FUSION_PASS_CHECK_NOLOG(convType != "DepthwiseConv2D" && !CopyAttr(source, target, "groups", false),
        return false);
    return true;
}

bool CopyReshapeAttrs(const GNode &source, GNode &target)
{
    FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, "axis", false), return false);
    FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, "num_axes", false), return false);
    return true;
}

bool BuildReshapeReplacement(es::EsGraphBuilder &builder, const GNode &source,
    const std::vector<es::EsTensorHolder> &boundaryTensors, std::vector<es::EsTensorHolder> &outputs,
    GNode &target)
{
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(source.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get source Reshape output desc failed."), return false);
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    target = BuildReshapeNode(graph, "BiasaddConvFusionReshape");
    FUSION_PASS_CHECK(es::AddEdgeAndUpdatePeerDesc(*graph, *boundaryTensors[2].GetProducer(),
            boundaryTensors[2].GetProducerOutIndex(), target, 0) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Connect bias to replacement Reshape failed."), return false);
    FUSION_PASS_CHECK(es::AddEdgeAndUpdatePeerDesc(*graph, *boundaryTensors[3].GetProducer(),
            boundaryTensors[3].GetProducerOutIndex(), target, 1) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Connect shape to replacement Reshape failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!CopyReshapeAttrs(source, target), return false);
    FUSION_PASS_CHECK(target.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update replacement Reshape output desc failed."), return false);
    outputs.emplace_back(builder.GetCGraphBuilder()->GetTensorHolderFromNode(target, 0));
    return true;
}

bool RestoreReshapeOutput(const GNode &source, GNode &target)
{
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(source.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get source Reshape output desc for restore failed."), return false);
    FUSION_PASS_CHECK(target.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Restore replacement Reshape output desc failed."), return false);
    return true;
}

bool RestoreConvDescs(GNode &target, const std::vector<TensorDesc> &inputDescs, const TensorDesc &outputDesc,
    const std::vector<int64_t> &normalizedShape)
{
    FUSION_PASS_CHECK(inputDescs.size() < 3U,
        OP_LOGE(kPassName, "Replacement input desc count is less than three."), return false);
    TensorDesc biasDesc = inputDescs[2];
    if (!normalizedShape.empty()) {
        biasDesc.SetShape(Shape(normalizedShape));
        biasDesc.SetOriginShape(Shape(normalizedShape));
    }
    biasDesc.SetFormat(static_cast<Format>(GetPrimaryFormat(inputDescs[0].GetFormat())));
    biasDesc.SetOriginFormat(inputDescs[0].GetOriginFormat());
    FUSION_PASS_CHECK(target.UpdateInputDesc(0, inputDescs[0]) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv input0 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(1, inputDescs[1]) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv input1 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(kBiasInput, biasDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv input2 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv output desc failed."), return false);
    return true;
}

bool CreateReplacementInputs(const std::unique_ptr<MatchResult> &matchResult,
    es::EsGraphBuilder &builder, std::vector<es::EsTensorHolder> &inputTensors,
    std::vector<TensorDesc> &inputDescs)
{
    std::vector<SubgraphInput> boundaryInputs;
    FUSION_PASS_CHECK(matchResult->ToSubgraphBoundary()->GetAllInputs(boundaryInputs) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get replacement boundary inputs failed."), return false);
    for (size_t index = 0; index < boundaryInputs.size(); ++index) {
        const auto matchedInput = boundaryInputs[index].GetAllInputs().at(0);
        TensorDesc desc;
        FUSION_PASS_CHECK(matchedInput.node.GetInputDesc(matchedInput.index, desc) != GRAPH_SUCCESS,
            OP_LOGE(kPassName, "Get replacement boundary input desc failed."), return false);
        inputDescs.emplace_back(desc);
        inputTensors.emplace_back(builder.CreateInput(static_cast<int64_t>(index),
            (std::string("input_") + std::to_string(index)).c_str(), desc.GetDataType(), desc.GetFormat(),
            desc.GetShape().GetDims()));
    }
    return true;
}

bool GetReplacementBiasShape(const GNode &conv, const GNode &biasConsumer, int32_t biasInputIndex,
    const AscendString &convType, std::vector<int64_t> &normalizedShape)
{
    if (!IsConstCandidate(biasConsumer, biasInputIndex)) {
        return true;
    }
    Tensor tensor;
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(biasConsumer.GetInputConstData(biasInputIndex, tensor) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get replacement Const bias data failed."), return false);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get original Conv output desc for replacement bias failed."), return false);
    FUSION_PASS_CHECK(!NormalizeConstShape(outputDesc, tensor.GetTensorDesc(), convType, normalizedShape),
        OP_LOGE(kPassName, "Normalize replacement bias shape failed."), return false);
    return true;
}

bool BuildTargetConv(Graph &graph, const GNode &source, const std::vector<es::EsTensorHolder> &boundaryTensors,
    GNode &target)
{
    AscendString convType;
    AscendString convName;
    source.GetType(convType);
    source.GetName(convName);
    target = BuildConvNode(&graph, convType.GetString(), convName.GetString());
    FUSION_PASS_CHECK(es::AddEdgeAndUpdatePeerDesc(graph, *boundaryTensors[0].GetProducer(),
            boundaryTensors[0].GetProducerOutIndex(), target, 0) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Connect x to target Conv failed."), return false);
    FUSION_PASS_CHECK(es::AddEdgeAndUpdatePeerDesc(graph, *boundaryTensors[1].GetProducer(),
            boundaryTensors[1].GetProducerOutIndex(), target, 1) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Connect filter to target Conv failed."), return false);
    FUSION_PASS_CHECK(es::AddEdgeAndUpdatePeerDesc(graph, *boundaryTensors[2].GetProducer(),
            boundaryTensors[2].GetProducerOutIndex(), target, kBiasInput) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Connect bias to target Conv input2 failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!CopyConvAttrs(source, target, convType), return false);
    return true;
}

bool RestoreReplacementDescs(const GNode &conv, const GNode &biasConsumer, int32_t biasInputIndex,
    const std::vector<TensorDesc> &inputDescs, GNode &target)
{
    AscendString convType;
    TensorDesc outputDesc;
    std::vector<int64_t> normalizedShape;
    conv.GetType(convType);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get original Conv output desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!GetReplacementBiasShape(conv, biasConsumer, biasInputIndex, convType, normalizedShape),
        return false);
    FUSION_PASS_CHECK_NOLOG(!RestoreConvDescs(target, inputDescs, outputDesc, normalizedShape), return false);
    return true;
}

bool RestoreOrdinaryDescs(const GNode &conv, const GNode &addNode, GNode &biasSource,
    const std::vector<TensorDesc> &inputDescs, GNode &target)
{
    FUSION_PASS_CHECK(inputDescs.size() < 3U,
        OP_LOGE(kPassName, "Replacement input desc count is less than three."), return false);
    AscendString convType;
    TensorDesc outputDesc;
    TensorDesc addInputDesc;
    TensorDesc sourceDesc;
    std::vector<int64_t> biasShape;
    conv.GetType(convType);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get original Conv output desc failed."), return false);
    FUSION_PASS_CHECK(addNode.GetInputDesc(0, addInputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get original Add input desc failed."), return false);
    FUSION_PASS_CHECK(biasSource.GetOutputDesc(0, sourceDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get original bias output desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!GetReplacementBiasShape(conv, addNode, 1, convType, biasShape), return false);
    if (biasShape.empty()) {
        biasShape = sourceDesc.GetShape().GetDims();
    }
    FUSION_PASS_CHECK(biasShape.empty(), OP_LOGE(kPassName, "Replacement bias shape is empty."), return false);
    sourceDesc.SetShape(Shape(biasShape));
    sourceDesc.SetOriginShape(Shape(biasShape));
    sourceDesc.SetFormat(static_cast<Format>(GetPrimaryFormat(addInputDesc.GetFormat())));
    sourceDesc.SetOriginFormat(addInputDesc.GetOriginFormat());
    FUSION_PASS_CHECK(biasSource.UpdateOutputDesc(0, sourceDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update bias source output desc failed."), return false);
    TensorDesc targetBiasDesc = sourceDesc;
    targetBiasDesc.SetOriginFormat(inputDescs[0].GetOriginFormat());
    FUSION_PASS_CHECK(target.UpdateInputDesc(0, inputDescs[0]) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv input0 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(1, inputDescs[1]) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv input1 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(kBiasInput, targetBiasDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv input2 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv output desc failed."), return false);
    return true;
}

bool RestoreReshapeDescs(const GNode &conv, const GNode &addNode, const GNode &reshape,
    const std::vector<TensorDesc> &inputDescs, GNode &target)
{
    FUSION_PASS_CHECK(inputDescs.size() < 3U,
        OP_LOGE(kPassName, "Replacement input desc count is less than three."), return false);
    const auto biasSource = reshape.GetInDataNodesAndPortIndexs(0).first;
    AscendString convType;
    TensorDesc outputDesc;
    TensorDesc addInputDesc;
    TensorDesc sourceDesc;
    std::vector<int64_t> biasShape;
    conv.GetType(convType);
    FUSION_PASS_CHECK(biasSource == nullptr,
        OP_LOGE(kPassName, "Get Reshape bias source failed."), return false);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get original Conv output desc failed."), return false);
    FUSION_PASS_CHECK(addNode.GetInputDesc(0, addInputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get original Add input desc failed."), return false);
    FUSION_PASS_CHECK(biasSource->GetOutputDesc(0, sourceDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Get original Reshape bias output desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!GetReplacementBiasShape(conv, reshape, 0, convType, biasShape), return false);
    if (biasShape.empty()) {
        biasShape = sourceDesc.GetShape().GetDims();
    }
    FUSION_PASS_CHECK(biasShape.empty(), OP_LOGE(kPassName, "Replacement bias shape is empty."), return false);
    sourceDesc.SetShape(Shape(biasShape));
    sourceDesc.SetOriginShape(Shape(biasShape));
    sourceDesc.SetFormat(static_cast<Format>(GetPrimaryFormat(addInputDesc.GetFormat())));
    sourceDesc.SetOriginFormat(addInputDesc.GetOriginFormat());
    FUSION_PASS_CHECK(biasSource->UpdateOutputDesc(0, sourceDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update bias source output desc failed."), return false);
    TensorDesc targetBiasDesc = sourceDesc;
    targetBiasDesc.SetOriginFormat(inputDescs[0].GetOriginFormat());
    FUSION_PASS_CHECK(target.UpdateInputDesc(0, inputDescs[0]) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv input0 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(1, inputDescs[1]) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv input1 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(kBiasInput, targetBiasDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv input2 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(kPassName, "Update target Conv output desc failed."), return false);
    return true;
}

void ReadMatchInfo(const std::unique_ptr<MatchResult> &matchResult,
    bool &hasDualOutputs, bool &isReshapeMode, GNode &conv, GNode &addNode)
{
    AscendString patternName;
    matchResult->GetPatternGraph().GetName(patternName);
    hasDualOutputs = patternName == kReshapeDualOutputPattern;
    isReshapeMode = hasDualOutputs || patternName == kReshapeSingleOutputPattern;
    NodeIo convOutput;
    NodeIo addOutput;
    matchResult->GetCapturedTensor(kConvCapture, convOutput);
    matchResult->GetCapturedTensor(kAddCapture, addOutput);
    conv = convOutput.node;
    addNode = addOutput.node;
}

} // namespace

std::vector<PatternUniqPtr> BiasaddConvFusionPass::Patterns()
{
    OP_LOGD(kPassName, "Begin to build BiasaddConv fusion patterns.");
    std::vector<PatternUniqPtr> patterns;
    for (const auto &convType : kConvTypes) {
        for (const auto &addType : kAddTypes) {
            patterns.emplace_back(MakeOrdinaryPattern(convType, addType));
        }
    }
    patterns.emplace_back(MakeReshapePattern(false));
    patterns.emplace_back(MakeReshapePattern(true));
    patterns.erase(std::remove(patterns.begin(), patterns.end(), nullptr), patterns.end());
    OP_LOGD(kPassName, "Build BiasaddConv fusion patterns success, pattern count is %zu.", patterns.size());
    return patterns;
}

bool BiasaddConvFusionPass::MeetRequirements(const std::unique_ptr<MatchResult> &matchResult)
{
    OP_LOGD(kPassName, "Begin to check BiasaddConv fusion requirements.");
    bool hasDualOutputs = false;
    bool isReshapeMode = false;
    GNode conv;
    GNode addNode;
    ReadMatchInfo(matchResult, hasDualOutputs, isReshapeMode, conv, addNode);
    const char *candidateType = hasDualOutputs ? "R dual-output" : (isReshapeMode ? "R single-output" : "ordinary");
    OP_LOGD(kPassName, "Current candidate is %s.", candidateType);
    FUSION_PASS_CHECK(!CheckExistingConvBias(conv), OP_LOGD(kPassName, "Conv already has bias, no fusion."),
        return false);
    PlatformInfo platformInfo;
    FUSION_PASS_CHECK_NOLOG(!QueryPlatform(platformInfo), return false);
    if (isReshapeMode) {
        NodeIo reshapeOutput;
        matchResult->GetCapturedTensor(kReshapeCapture, reshapeOutput);
        return CheckReshapeBias(reshapeOutput.node);
    }
    AscendString convType;
    conv.GetType(convType);
    const auto bias = addNode.GetInDataNodesAndPortIndexs(1).first;
    AscendString biasType;
    bias->GetType(biasType);
    if (biasType == "Variable") {
        return CheckVariableBias(addNode);
    }
    if (biasType == "Const" || (biasType == "Data" && IsConstCandidate(addNode, 1))) {
        return CheckConstBias(conv, addNode, convType);
    }
    return CheckPlaceholderBias(conv, addNode, convType, SupportsFixPipe(platformInfo));
}

GraphUniqPtr BiasaddConvFusionPass::Replacement(const std::unique_ptr<MatchResult> &matchResult)
{
    OP_LOGD(kPassName, "Begin to build BiasaddConv replacement.");
    bool hasDualOutputs = false;
    bool isReshapeMode = false;
    GNode conv;
    GNode addNode;
    ReadMatchInfo(matchResult, hasDualOutputs, isReshapeMode, conv, addNode);
    GNode biasSource;
    if (!isReshapeMode) {
        const auto source = addNode.GetInDataNodesAndPortIndexs(1).first;
        biasSource = *source;
    }
    es::EsGraphBuilder builder(kPassName);
    std::vector<es::EsTensorHolder> boundaryTensors;
    std::vector<TensorDesc> inputDescs;
    FUSION_PASS_CHECK_NOLOG(!CreateReplacementInputs(matchResult, builder, boundaryTensors, inputDescs),
        return nullptr);
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode targetConv;
    GNode sourceReshape;
    if (isReshapeMode) {
        NodeIo reshapeOutput;
        matchResult->GetCapturedTensor(kReshapeCapture, reshapeOutput);
        sourceReshape = reshapeOutput.node;
    }
    const GNode &biasConsumer = isReshapeMode ? sourceReshape : addNode;
    const int32_t biasInputIndex = isReshapeMode ? 0 : 1;
    FUSION_PASS_CHECK_NOLOG(!BuildTargetConv(*graph, conv, boundaryTensors, targetConv), return nullptr);
    FUSION_PASS_CHECK_NOLOG(
        !RestoreReplacementDescs(conv, biasConsumer, biasInputIndex, inputDescs, targetConv), return nullptr);
    std::vector<Shape> inputShapes;
    for (const auto &desc : inputDescs) {
        inputShapes.emplace_back(desc.GetShape());
    }
    std::vector<es::EsTensorHolder> outputs;
    outputs.emplace_back(builder.GetCGraphBuilder()->GetTensorHolderFromNode(targetConv, 0));
    GNode targetReshape;
    if (isReshapeMode && hasDualOutputs) {
        FUSION_PASS_CHECK_NOLOG(
            !BuildReshapeReplacement(builder, sourceReshape, boundaryTensors, outputs, targetReshape), return nullptr);
    }
    auto replacement = builder.BuildAndReset(outputs);
    FUSION_PASS_CHECK(replacement == nullptr, OP_LOGE(kPassName, "Build replacement graph failed."),
        return nullptr);
    FUSION_PASS_CHECK(GeUtils::InferShape(*replacement, inputShapes) != SUCCESS,
        OP_LOGE(kPassName, "InferShape for BiasaddConv replacement failed."), return nullptr);
    if (isReshapeMode) {
        FUSION_PASS_CHECK_NOLOG(
            !RestoreReshapeDescs(conv, addNode, sourceReshape, inputDescs, targetConv), return nullptr);
    } else {
        FUSION_PASS_CHECK_NOLOG(
            !RestoreOrdinaryDescs(conv, addNode, biasSource, inputDescs, targetConv), return nullptr);
    }
    FUSION_PASS_CHECK_NOLOG(
        isReshapeMode && hasDualOutputs && !RestoreReshapeOutput(sourceReshape, targetReshape), return nullptr);
    OP_LOGD(kPassName, "Build BiasaddConv replacement success.");
    return replacement;
}

REG_FUSION_PASS(BiasaddConvFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
