/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file biasadd_conv_fusion_pass.cpp
 * \brief Fuse Conv + (Bias)Add into a Conv with its bias input.
 *
 * The implementation deliberately keeps the old Conv IR construction in the
 * ES-compatible builder, but all decisions are made from the frozen graph
 * contract.  In particular, the four T/C/R/P classifications are kept
 * separate and the replacement never guesses the meaning of a boundary input.
 */

#include "biasadd_conv_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "compliant_node_builder.h"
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
constexpr char kMatmulHasBiasAttr[] = "matmul_has_bias";
constexpr char kFixPipeIntrinsic[] = "Intrinsic_fix_pipe_l0c2out";

constexpr int32_t kConvCaptureIndex = 0;
constexpr int32_t kTailCaptureIndex = 1;
constexpr int32_t kReshapeCaptureIndex = 2;
constexpr int32_t kBiasInputIndex = 2;
constexpr int32_t kOffsetWInputIndex = 3;

const std::vector<std::string> kConvTypes = {"Conv2D", "DepthwiseConv2D", "Conv3D"};
const std::vector<std::string> kTailTypes = {"Add", "BiasAdd"};

enum class BiasMode { kVariable, kConst, kReshape, kPlaceholder };

struct BoundaryPort {
    int32_t boundaryIndex = -1;
    NodeIo matchedPort;
};

struct FusionPlan {
    bool valid = false;
    bool isReshapeMode = false;
    bool exposeReshape = false;
    bool hasOffsetW = false;
    BiasMode biasMode = BiasMode::kConst;

    GNode convNode;
    GNode tailNode;
    GNode reshapeNode;
    GNodePtr biasNode = nullptr;
    int32_t biasOutputIndex = 0;

    std::string convType;
    std::string tailType;
    std::vector<int64_t> normalizedBiasShape;

    BoundaryPort x;
    BoundaryPort filter;
    BoundaryPort bias;
    BoundaryPort offsetW;
    BoundaryPort shape;

    TensorDesc xDesc;
    TensorDesc filterDesc;
    TensorDesc biasDesc;
    TensorDesc offsetWDesc;
    TensorDesc convOutputDesc;
    TensorDesc shapeDesc;
    TensorDesc reshapeOutputDesc;
};

bool HasRequiredConvAttrs(const GNode &source);

bool GetNodeType(const GNode &node, std::string &type)
{
    AscendString value;
    if (node.GetType(value) != GRAPH_SUCCESS) {
        return false;
    }
    type = value.GetString();
    return true;
}

bool GetNodeName(const GNode &node, std::string &name)
{
    AscendString value;
    if (node.GetName(value) != GRAPH_SUCCESS) {
        return false;
    }
    name = value.GetString();
    return true;
}

bool SameNode(const GNode &lhs, const GNode &rhs)
{
    std::string lhsName;
    std::string rhsName;
    std::string lhsType;
    std::string rhsType;
    return GetNodeName(lhs, lhsName) && GetNodeName(rhs, rhsName) && GetNodeType(lhs, lhsType) &&
        GetNodeType(rhs, rhsType) && !lhsName.empty() && lhsName == rhsName && lhsType == rhsType;
}

GNodePtr GetInputSourceNode(const GNode &node, int32_t inputIndex, int32_t *outputIndex = nullptr)
{
    const auto source = node.GetInDataNodesAndPortIndexs(inputIndex);
    if (outputIndex != nullptr) {
        *outputIndex = source.second;
    }
    return source.first;
}

bool IsSupportedConv(const std::string &type)
{
    return std::find(kConvTypes.begin(), kConvTypes.end(), type) != kConvTypes.end();
}

bool IsSupportedTail(const std::string &type)
{
    return std::find(kTailTypes.begin(), kTailTypes.end(), type) != kTailTypes.end();
}

bool IsDepthwise(const std::string &type)
{
    return type == "DepthwiseConv2D";
}

bool IsStaticDesc(const TensorDesc &desc, bool requireNonEmptyShape)
{
    if (desc.GetDataType() == DT_UNDEFINED || desc.GetFormat() == FORMAT_RESERVED ||
        desc.GetFormat() == FORMAT_NULL || desc.GetOriginFormat() == FORMAT_RESERVED ||
        desc.GetOriginFormat() == FORMAT_NULL) {
        return false;
    }
    const auto shape = desc.GetShape().GetDims();
    const auto originShape = desc.GetOriginShape().GetDims();
    if (requireNonEmptyShape && (shape.empty() || originShape.empty())) {
        return false;
    }
    for (const auto dim : shape) {
        if (dim < 0) {
            return false;
        }
    }
    for (const auto dim : originShape) {
        if (dim < 0) {
            return false;
        }
    }
    return true;
}

bool DescsCompatible(const TensorDesc &lhs, const TensorDesc &rhs)
{
    return lhs.GetShape().GetDims() == rhs.GetShape().GetDims() &&
        lhs.GetOriginShape().GetDims() == rhs.GetOriginShape().GetDims() &&
        lhs.GetDataType() == rhs.GetDataType() && lhs.GetFormat() == rhs.GetFormat() &&
        lhs.GetOriginFormat() == rhs.GetOriginFormat();
}

bool ReadDesc(const GNode &node, bool input, int32_t index, TensorDesc &desc, bool requireNonEmptyShape = true)
{
    const auto status = input ? node.GetInputDesc(index, desc) : node.GetOutputDesc(index, desc);
    return status == GRAPH_SUCCESS && IsStaticDesc(desc, requireNonEmptyShape);
}

bool ReadConstTensor(const GNode &consumer, int32_t inputIndex, Tensor &tensor)
{
    if (consumer.GetInputConstData(inputIndex, tensor) != GRAPH_SUCCESS) {
        return false;
    }
    return tensor.GetData() != nullptr && tensor.GetSize() != 0U &&
        IsStaticDesc(tensor.GetTensorDesc(), false);
}

bool IsDirectConstBackedData(const GNode &dataNode, bool &parentIsConst, bool &hasParent)
{
    parentIsConst = false;
    hasParent = false;
    const auto parent = dataNode.GetInDataNodesAndPortIndexs(0).first;
    if (parent == nullptr) {
        return true;
    }
    hasParent = true;
    std::string parentType;
    if (!GetNodeType(*parent, parentType)) {
        return false;
    }
    parentIsConst = parentType == "Const";
    return true;
}

bool GetPatternFlags(const std::unique_ptr<MatchResult> &matchResult, bool &isReshapeMode,
    bool &exposeReshape, bool &patternHasOffset)
{
    isReshapeMode = false;
    exposeReshape = false;
    patternHasOffset = false;
    AscendString patternName;
    if (matchResult == nullptr || matchResult->GetPatternGraph().GetName(patternName) != GRAPH_SUCCESS) {
        return false;
    }
    const std::string name = patternName.GetString();
    isReshapeMode = name.find("_R_") != std::string::npos;
    exposeReshape = name.find("_R_double") != std::string::npos;
    patternHasOffset = name.find("_offset") != std::string::npos;
    return true;
}

bool GetCapturedNode(const std::unique_ptr<MatchResult> &matchResult, int32_t captureIndex, GNode &node)
{
    NodeIo captured;
    if (matchResult == nullptr || matchResult->GetCapturedTensor(captureIndex, captured) != SUCCESS) {
        return false;
    }
    node = captured.node;
    return true;
}

bool GetBoundaryInputs(const std::unique_ptr<MatchResult> &matchResult, std::vector<SubgraphInput> &inputs)
{
    if (matchResult == nullptr || matchResult->ToSubgraphBoundary() == nullptr ||
        matchResult->ToSubgraphBoundary()->GetAllInputs(inputs) != GRAPH_SUCCESS || inputs.empty()) {
        return false;
    }
    return true;
}

bool FindBoundaryPort(const std::vector<SubgraphInput> &inputs, const GNode &node, int32_t inputIndex,
    BoundaryPort &result)
{
    result = BoundaryPort();
    for (size_t boundaryIndex = 0; boundaryIndex < inputs.size(); ++boundaryIndex) {
        const auto matchedInputs = inputs[boundaryIndex].GetAllInputs();
        for (const auto &matched : matchedInputs) {
            if (SameNode(matched.node, node) && matched.index == inputIndex) {
                if (result.boundaryIndex >= 0 && result.boundaryIndex != static_cast<int32_t>(boundaryIndex)) {
                    return false;
                }
                result.boundaryIndex = static_cast<int32_t>(boundaryIndex);
                result.matchedPort = matched;
            }
        }
    }
    return result.boundaryIndex >= 0;
}

bool GetBoundaryInputDesc(const std::vector<SubgraphInput> &inputs, int32_t index, TensorDesc &desc,
    bool requireNonEmptyShape = true)
{
    if (index < 0 || static_cast<size_t>(index) >= inputs.size()) {
        return false;
    }
    const auto matchedInputs = inputs[static_cast<size_t>(index)].GetAllInputs();
    if (matchedInputs.empty()) {
        return false;
    }
    if (matchedInputs[0].node.GetInputDesc(matchedInputs[0].index, desc) == GRAPH_SUCCESS &&
        IsStaticDesc(desc, requireNonEmptyShape) &&
        (requireNonEmptyShape || !desc.GetShape().GetDims().empty() || !desc.GetOriginShape().GetDims().empty())) {
        return true;
    }
    int32_t sourceOutputIndex = -1;
    const auto source = GetInputSourceNode(matchedInputs[0].node, matchedInputs[0].index, &sourceOutputIndex);
    return source != nullptr && source->GetOutputDesc(sourceOutputIndex, desc) == GRAPH_SUCCESS &&
        IsStaticDesc(desc, requireNonEmptyShape);
}

bool HasUnsafeControlEdges(const GNode &node)
{
    return !node.GetInControlNodes().empty() || !node.GetOutControlNodes().empty();
}

bool QueryPlatform(PlatformInfo &platformInfo)
{
    OptionalInfo optionalInfo;
    return PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) == SUCCESS;
}

bool SupportsFixPipe(const PlatformInfo &platformInfo)
{
    return platformInfo.ai_core_intrinsic_dtype_map.find(kFixPipeIntrinsic) !=
        platformInfo.ai_core_intrinsic_dtype_map.end();
}

bool NormalizeConstShape(const GNode &convNode, const TensorDesc &biasDesc, const std::string &convType,
    std::vector<int64_t> &normalized)
{
    const auto dims = biasDesc.GetOriginShape().GetDims();
    if (dims.empty()) {
        return false;
    }
    for (const auto dim : dims) {
        if (dim < 0) {
            return false;
        }
    }
    if (dims.size() == 1U) {
        if (dims[0] <= 0) {
            return false;
        }
        if (convType == "Conv2D" || convType == "DepthwiseConv2D") {
            TensorDesc outputDesc;
            if (!ReadDesc(convNode, false, 0, outputDesc)) {
                return false;
            }
            const auto outputDims = outputDesc.GetOriginShape().GetDims();
            size_t channelIndex = 0U;
            if (outputDesc.GetOriginFormat() == FORMAT_NCHW) {
                channelIndex = 1U;
            } else if (outputDesc.GetOriginFormat() == FORMAT_NHWC) {
                channelIndex = 3U;
            } else if (outputDesc.GetOriginFormat() == FORMAT_HWCN) {
                channelIndex = 2U;
            } else {
                return false;
            }
            if (channelIndex >= outputDims.size() || outputDims[channelIndex] != dims[0]) {
                return false;
            }
        }
        normalized = dims;
        return true;
    }

    int64_t oneCount = 0;
    int64_t lastNonOne = 1;
    for (const auto dim : dims) {
        if (dim == 1) {
            ++oneCount;
        } else {
            if (dim <= 0) {
                return false;
            }
            lastNonOne = dim;
        }
    }
    if (oneCount < 4) {
        return false;
    }
    normalized = {lastNonOne};
    return true;
}

bool IsPositiveRankOne(const TensorDesc &desc)
{
    const auto dims = desc.GetOriginShape().GetDims();
    return dims.size() == 1U && dims[0] > 0;
}

// Build an old Conv type in an ES graph.  DepthwiseConv2D has no groups IR
// attribute; declaring one would make the replacement graph non-compliant.
GNode BuildConvNode(Graph *graph, const std::string &type, const std::string &name)
{
    std::vector<es::CompliantNodeBuilder::IrAttrDef> attrs = {
        {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()},
        {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {"offset_x", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
        {"_op_impl_mode_enum", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
        {"padding", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {"auto_pad", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {kMatmulHasBiasAttr, es::CompliantNodeBuilder::kEsAttrOptional, "Bool", AttrValue()}
    };
    if (!IsDepthwise(type)) {
        attrs.push_back({"groups", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()});
    }
    es::CompliantNodeBuilder builder(graph);
    builder.OpType(type.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs(std::move(attrs));
    return builder.Build();
}

GNode BuildBinaryNode(Graph *graph, const std::string &type, const std::string &name)
{
    return es::CompliantNodeBuilder(graph)
        .OpType(type.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

GNode BuildReshapeNode(Graph *graph, const std::string &name)
{
    return es::CompliantNodeBuilder(graph)
        .OpType("Reshape")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"axis", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"num_axes", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}
        })
        .Build();
}

es::EsTensorHolder BuildPatternConv(es::EsGraphBuilder &builder, const es::EsTensorHolder &x,
    const es::EsTensorHolder &filter, const std::string &type, const es::EsTensorHolder *offsetW)
{
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConvNode(graph, type, type + "_pattern");
    if (es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) != GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) !=
            GRAPH_SUCCESS) {
        return es::EsTensorHolder();
    }
    if (offsetW != nullptr &&
        es::AddEdgeAndUpdatePeerDesc(*graph, *offsetW->GetProducer(), offsetW->GetProducerOutIndex(), conv,
            kOffsetWInputIndex) != GRAPH_SUCCESS) {
        return es::EsTensorHolder();
    }
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, 0));
}

PatternUniqPtr MakeOrdinaryPattern(const std::string &convType, const std::string &tailType, bool hasOffsetW)
{
    const std::string name = std::string(kPassName) + "_" + convType + "_" + tailType +
        (hasOffsetW ? "_offset" : "");
    es::EsGraphBuilder builder(name.c_str());
    auto x = builder.CreateInput(0);
    auto filter = builder.CreateInput(1);
    auto bias = builder.CreateInput(2);
    es::EsTensorHolder offsetW;
    if (hasOffsetW) {
        offsetW = builder.CreateInput(3);
    }
    const auto convOutput = BuildPatternConv(builder, x, filter, convType, hasOffsetW ? &offsetW : nullptr);
    if (convOutput.GetProducer() == nullptr) {
        return nullptr;
    }
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode tail;
    if (tailType == "Add") {
        tail = BuildBinaryNode(graph, "Add", "Add_pattern");
    } else {
        tail = es::CompliantNodeBuilder(graph)
            .OpType("BiasAdd")
            .Name("BiasAdd_pattern")
            .IrDefInputs({
                {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
            })
            .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .IrDefAttrs({{"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}})
            .Build();
    }
    if (es::AddEdgeAndUpdatePeerDesc(*graph, *convOutput.GetProducer(), convOutput.GetProducerOutIndex(), tail, 0) !=
            GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), tail, 1) != GRAPH_SUCCESS) {
        return nullptr;
    }
    const auto result = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
    auto builtGraph = builder.BuildAndReset({result});
    if (builtGraph == nullptr) {
        return nullptr;
    }
    auto pattern = std::make_unique<Pattern>(std::move(*builtGraph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({*result.GetProducer(), 0});
    return pattern;
}

PatternUniqPtr MakeReshapePattern(bool hasOffsetW, bool exposeReshape)
{
    const std::string name = std::string(kPassName) + "_Conv3D_Add_R_" +
        (exposeReshape ? "double" : "single") + (hasOffsetW ? "_offset" : "");
    es::EsGraphBuilder builder(name.c_str());
    auto x = builder.CreateInput(0);
    auto filter = builder.CreateInput(1);
    auto biasData = builder.CreateInput(2);
    auto shape = builder.CreateInput(3);
    es::EsTensorHolder offsetW;
    if (hasOffsetW) {
        offsetW = builder.CreateInput(4);
    }
    const auto convOutput = BuildPatternConv(builder, x, filter, "Conv3D", hasOffsetW ? &offsetW : nullptr);
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode reshape = BuildReshapeNode(graph, "Reshape_pattern");
    GNode add = BuildBinaryNode(graph, "Add", "Add_pattern");
    if (es::AddEdgeAndUpdatePeerDesc(*graph, *biasData.GetProducer(), biasData.GetProducerOutIndex(), reshape, 0) !=
            GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshape, 1) !=
            GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, *convOutput.GetProducer(), convOutput.GetProducerOutIndex(), add, 0) !=
            GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, reshape, 0, add, 1) != GRAPH_SUCCESS) {
        return nullptr;
    }
    const auto reshapeOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(reshape, 0));
    const auto addOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(add, 0));
    std::vector<es::EsTensorHolder> outputs = {addOutput};
    if (exposeReshape) {
        outputs.emplace_back(reshapeOutput);
    }
    auto builtGraph = builder.BuildAndReset(outputs);
    if (builtGraph == nullptr) {
        return nullptr;
    }
    auto pattern = std::make_unique<Pattern>(std::move(*builtGraph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({add, 0});
    pattern->CaptureTensor({reshape, 0});
    return pattern;
}

bool AnalyzeBias(const GNode &convNode, const GNode &tailNode, const GNode &reshapeNode,
    const std::string &convType, const std::string &tailType, bool isReshapeMode,
    bool isFixPipe, BiasMode &mode, GNodePtr &biasNode, TensorDesc &biasDesc,
    std::vector<int64_t> &normalizedShape, TensorDesc &shapeDesc)
{
    const GNode *biasConsumer = &tailNode;
    int32_t biasInputIndex = 1;
    if (isReshapeMode) {
        if (convType != "Conv3D" || tailType != "Add") {
            return false;
        }
        biasConsumer = &reshapeNode;
        biasInputIndex = 0;
        const auto shapeSource = GetInputSourceNode(reshapeNode, 1);
        if (shapeSource == nullptr) {
            return false;
        }
        std::string shapeType;
        if (!GetNodeType(*shapeSource, shapeType) || shapeType != "Data") {
            return false;
        }
        bool shapeParentConst = false;
        bool shapeHasParent = false;
        if (!IsDirectConstBackedData(*shapeSource, shapeParentConst, shapeHasParent) || shapeParentConst) {
            return false;
        }
        (void)shapeHasParent;
        Tensor shapeInputDesc;
        TensorDesc nodeShapeDesc;
        if (reshapeNode.GetInputDesc(1, nodeShapeDesc) == GRAPH_SUCCESS && IsStaticDesc(nodeShapeDesc, true)) {
            shapeDesc = nodeShapeDesc;
        }
        if (!IsStaticDesc(shapeDesc, true) ||
            (shapeDesc.GetDataType() != DT_INT32 && shapeDesc.GetDataType() != DT_INT64)) {
            return false;
        }
        if (ReadConstTensor(reshapeNode, 1, shapeInputDesc)) {
            return false;
        }
    }

    biasNode = GetInputSourceNode(*biasConsumer, biasInputIndex);
    if (biasNode == nullptr) {
        return false;
    }
    std::string biasType;
    if (!GetNodeType(*biasNode, biasType)) {
        return false;
    }
    TensorDesc nodeBiasDesc;
    if (biasConsumer->GetInputDesc(biasInputIndex, nodeBiasDesc) == GRAPH_SUCCESS &&
        IsStaticDesc(nodeBiasDesc, false) &&
        (!nodeBiasDesc.GetShape().GetDims().empty() || !nodeBiasDesc.GetOriginShape().GetDims().empty())) {
        biasDesc = nodeBiasDesc;
    }
    if (!IsStaticDesc(biasDesc, false)) {
        return false;
    }

    if (isReshapeMode) {
        bool parentConst = false;
        bool biasHasParent = false;
        if (biasType == "Data") {
            if (!IsDirectConstBackedData(*biasNode, parentConst, biasHasParent)) {
                return false;
            }
            if (biasHasParent && !parentConst) {
                return false;
            }
        } else if (biasType != "Const") {
            return false;
        }
        Tensor biasTensor;
        if (!ReadConstTensor(*biasConsumer, biasInputIndex, biasTensor)) {
            return false;
        }
        const auto tensorDesc = biasTensor.GetTensorDesc();
        if (!IsStaticDesc(tensorDesc, true) || !IsPositiveRankOne(tensorDesc) ||
            (tensorDesc.GetDataType() != DT_FLOAT16 && tensorDesc.GetDataType() != DT_FLOAT)) {
            return false;
        }
        normalizedShape = tensorDesc.GetOriginShape().GetDims();
        mode = BiasMode::kReshape;
        return true;
    }

    if (biasType == "Variable") {
        if (tailType != "BiasAdd") {
            return false;
        }
        mode = BiasMode::kVariable;
        normalizedShape = biasDesc.GetOriginShape().GetDims();
        return true;
    }

    if (biasType == "Const") {
        Tensor biasTensor;
        if (!ReadConstTensor(*biasConsumer, biasInputIndex, biasTensor)) {
            return false;
        }
        if (!NormalizeConstShape(convNode, biasDesc, convType, normalizedShape)) {
            return false;
        }
        mode = BiasMode::kConst;
        return true;
    }

    if (biasType != "Data") {
        return false;
    }
    bool parentConst = false;
    bool biasHasParent = false;
    if (!IsDirectConstBackedData(*biasNode, parentConst, biasHasParent)) {
        return false;
    }
    (void)parentConst;
    (void)biasHasParent;
    Tensor biasTensor;
    const graphStatus constStatus = biasConsumer->GetInputConstData(biasInputIndex, biasTensor);
    if (constStatus == GRAPH_SUCCESS) {
        // A readable Const-backed Data is C.  The source tensor must still be
        // complete; malformed Const payloads are rejected below rather than
        // being treated as a direct P placeholder.
        if (!ReadConstTensor(*biasConsumer, biasInputIndex, biasTensor) ||
            !NormalizeConstShape(convNode, biasDesc, convType, normalizedShape)) {
            return false;
        }
        mode = BiasMode::kConst;
        return true;
    }

    // The ES API uses GRAPH_NODE_WITHOUT_CONST_INPUT for an ordinary Data
    // source (including a non-Const parent mapping).  Any other read failure
    // means a Const source was found but its payload/description is not
    // usable; rejecting it prevents an unsafe C-to-P downgrade.
    if (constStatus != GRAPH_NODE_WITHOUT_CONST_INPUT || !isFixPipe || convType == "Conv3D") {
        return false;
    }
    if (!IsPositiveRankOne(biasDesc)) {
        return false;
    }
    for (const auto dim : biasDesc.GetOriginShape().GetDims()) {
        if (dim < 0) {
            return false;
        }
    }
    normalizedShape = biasDesc.GetOriginShape().GetDims();
    mode = BiasMode::kPlaceholder;
    return true;
}

bool BuildPlan(const std::unique_ptr<MatchResult> &matchResult, FusionPlan &plan)
{
    plan = FusionPlan();
    if (!GetCapturedNode(matchResult, kConvCaptureIndex, plan.convNode) ||
        !GetCapturedNode(matchResult, kTailCaptureIndex, plan.tailNode)) {
        return false;
    }
    NodeIo reshapeCapture;
    const bool hasReshapeCapture = matchResult->GetCapturedTensor(kReshapeCaptureIndex, reshapeCapture) == SUCCESS;
    if (hasReshapeCapture) {
        plan.reshapeNode = reshapeCapture.node;
    }
    bool patternIsReshape = false;
    bool patternExposesReshape = false;
    bool patternHasOffsetW = false;
    if (!GetPatternFlags(matchResult, patternIsReshape, patternExposesReshape, patternHasOffsetW)) {
        return false;
    }
    if (patternIsReshape != hasReshapeCapture) {
        return false;
    }
    if (!GetNodeType(plan.convNode, plan.convType) || !GetNodeType(plan.tailNode, plan.tailType) ||
        !IsSupportedConv(plan.convType) || !IsSupportedTail(plan.tailType)) {
        return false;
    }
    if (patternIsReshape && (plan.convType != "Conv3D" || plan.tailType != "Add")) {
        return false;
    }
    if (!HasRequiredConvAttrs(plan.convNode)) {
        return false;
    }
    if (!patternIsReshape && hasReshapeCapture) {
        return false;
    }

    const auto convConsumers = plan.convNode.GetOutDataNodesAndPortIndexs(0);
    if (convConsumers.size() != 1U || convConsumers[0].first == nullptr || convConsumers[0].second != 0 ||
        !SameNode(*convConsumers[0].first, plan.tailNode)) {
        return false;
    }
    if (GetInputSourceNode(plan.tailNode, 0) == nullptr ||
        !SameNode(*GetInputSourceNode(plan.tailNode, 0), plan.convNode) ||
        GetInputSourceNode(plan.tailNode, 1) == nullptr) {
        return false;
    }
    if (GetInputSourceNode(plan.convNode, 0) == nullptr || GetInputSourceNode(plan.convNode, 1) == nullptr ||
        GetInputSourceNode(plan.convNode, kBiasInputIndex) != nullptr) {
        return false;
    }
    const bool actualHasOffset = GetInputSourceNode(plan.convNode, kOffsetWInputIndex) != nullptr;
    if (actualHasOffset != patternHasOffsetW) {
        return false;
    }

    if (HasUnsafeControlEdges(plan.convNode) || HasUnsafeControlEdges(plan.tailNode) ||
        (patternIsReshape && HasUnsafeControlEdges(plan.reshapeNode))) {
        return false;
    }
    if (!ReadDesc(plan.convNode, false, 0, plan.convOutputDesc)) {
        return false;
    }

    std::vector<SubgraphInput> inputs;
    if (!GetBoundaryInputs(matchResult, inputs)) {
        return false;
    }
    std::vector<SubgraphOutput> outputs;
    if (matchResult->ToSubgraphBoundary()->GetAllOutputs(outputs) != GRAPH_SUCCESS) {
        return false;
    }
    for (const auto &output : outputs) {
        NodeIo outputIo;
        if (output.GetOutput(outputIo) != GRAPH_SUCCESS) {
            return false;
        }
        if (SameNode(outputIo.node, plan.convNode) && outputIo.index == 0) {
            // The original Conv output is being deleted from the matched
            // path; retaining a direct graph output would require a second
            // replacement output, which is outside this contract.
            return false;
        }
    }
    if (!FindBoundaryPort(inputs, plan.convNode, 0, plan.x) ||
        !FindBoundaryPort(inputs, plan.convNode, 1, plan.filter) ||
        (actualHasOffset && !FindBoundaryPort(inputs, plan.convNode, kOffsetWInputIndex, plan.offsetW))) {
        return false;
    }
    if (patternIsReshape) {
        std::string reshapeType;
        if (!GetNodeType(plan.reshapeNode, reshapeType) || reshapeType != "Reshape") {
            return false;
        }
        if (GetInputSourceNode(plan.tailNode, 1) == nullptr ||
            !SameNode(*GetInputSourceNode(plan.tailNode, 1), plan.reshapeNode) ||
            !FindBoundaryPort(inputs, plan.reshapeNode, 0, plan.bias) ||
            !FindBoundaryPort(inputs, plan.reshapeNode, 1, plan.shape)) {
            return false;
        }
        if (!GetBoundaryInputDesc(inputs, plan.shape.boundaryIndex, plan.shapeDesc) ||
            !ReadDesc(plan.reshapeNode, false, 0, plan.reshapeOutputDesc)) {
            return false;
        }
        const auto reshapeConsumers = plan.reshapeNode.GetOutDataNodesAndPortIndexs(0);
        if (outputs.size() != (patternExposesReshape ? 2U : 1U)) {
            return false;
        }
        bool reshapeIsExternalOutput = false;
        for (const auto &output : outputs) {
            NodeIo outputIo;
            if (output.GetOutput(outputIo) != GRAPH_SUCCESS) {
                return false;
            }
            if (SameNode(outputIo.node, plan.reshapeNode) && outputIo.index == 0) {
                reshapeIsExternalOutput = true;
            }
        }
        if ((!patternExposesReshape && (reshapeConsumers.size() != 1U || reshapeIsExternalOutput)) ||
            (patternExposesReshape && reshapeConsumers.size() < 1U && !reshapeIsExternalOutput) ||
            (patternExposesReshape && !reshapeIsExternalOutput && reshapeConsumers.size() < 2U)) {
            return false;
        }
        plan.isReshapeMode = true;
        plan.exposeReshape = patternExposesReshape;
    } else {
        if (!FindBoundaryPort(inputs, plan.tailNode, 1, plan.bias)) {
            return false;
        }
    }
    const bool boundaryX = GetBoundaryInputDesc(inputs, plan.x.boundaryIndex, plan.xDesc);
    const bool boundaryFilter = GetBoundaryInputDesc(inputs, plan.filter.boundaryIndex, plan.filterDesc);
    const bool boundaryBias = GetBoundaryInputDesc(inputs, plan.bias.boundaryIndex, plan.biasDesc, false);
    const bool boundaryOffset = !actualHasOffset || GetBoundaryInputDesc(inputs, plan.offsetW.boundaryIndex,
        plan.offsetWDesc);
    if (!boundaryX || !boundaryFilter || !boundaryBias || !boundaryOffset) {
        return false;
    }
    TensorDesc tailInput0Desc;
    if (plan.tailNode.GetInputDesc(0, tailInput0Desc) == GRAPH_SUCCESS &&
        IsStaticDesc(tailInput0Desc, true) && !DescsCompatible(plan.convOutputDesc, tailInput0Desc)) {
        return false;
    }

    PlatformInfo platformInfo;
    bool fixPipe = false;
    if (!patternIsReshape) {
        std::string biasType;
        GNodePtr tailBias = GetInputSourceNode(plan.tailNode, 1);
        if (tailBias == nullptr || !GetNodeType(*tailBias, biasType)) {
            return false;
        }
        if (biasType == "Data") {
            if (!QueryPlatform(platformInfo)) {
                return false;
            }
            fixPipe = SupportsFixPipe(platformInfo);
        }
    }
    if (!AnalyzeBias(plan.convNode, plan.tailNode, plan.reshapeNode, plan.convType, plan.tailType,
        patternIsReshape, fixPipe, plan.biasMode, plan.biasNode, plan.biasDesc,
        plan.normalizedBiasShape, plan.shapeDesc)) {
        return false;
    }
    if (patternIsReshape) {
        TensorDesc reshapeBiasDesc;
        if (ReadDesc(plan.reshapeNode, true, 0, reshapeBiasDesc)) {
            plan.biasDesc = reshapeBiasDesc;
        }
        if (!IsStaticDesc(plan.biasDesc, false)) {
            return false;
        }
        if (plan.biasMode != BiasMode::kReshape) {
            return false;
        }
    }
    plan.hasOffsetW = actualHasOffset;
    plan.valid = true;
    return true;
}

bool CopyAttr(const GNode &source, GNode &target, const std::string &name, bool required)
{
    AttrValue value;
    const auto status = source.GetAttr(AscendString(name.c_str()), value);
    if (status != GRAPH_SUCCESS) {
        return !required;
    }
    return target.SetAttr(AscendString(name.c_str()), value) == GRAPH_SUCCESS;
}

bool CopyConvAttrs(const GNode &source, GNode &target, const std::string &convType)
{
    if (!CopyAttr(source, target, "strides", true) || !CopyAttr(source, target, "pads", true) ||
        !CopyAttr(source, target, "dilations", false) || !CopyAttr(source, target, "data_format", false) ||
        !CopyAttr(source, target, "offset_x", false) || (!IsDepthwise(convType) && !CopyAttr(source, target, "groups", false)) ||
        !CopyAttr(source, target, "_op_impl_mode_enum", false) || !CopyAttr(source, target, "padding", false) ||
        !CopyAttr(source, target, "auto_pad", false)) {
        return false;
    }
    bool hasBias = true;
    return target.SetAttr(AscendString(kMatmulHasBiasAttr), hasBias) == GRAPH_SUCCESS;
}

bool HasRequiredConvAttrs(const GNode &source)
{
    AttrValue strides;
    AttrValue pads;
    return source.GetAttr(AscendString("strides"), strides) == GRAPH_SUCCESS &&
        source.GetAttr(AscendString("pads"), pads) == GRAPH_SUCCESS;
}

bool CopyReshapeAttrs(const GNode &source, GNode &target)
{
    return CopyAttr(source, target, "axis", false) && CopyAttr(source, target, "num_axes", false);
}

bool Connect(Graph &graph, const es::EsTensorHolder &source, GNode &target, int32_t inputIndex)
{
    return es::AddEdgeAndUpdatePeerDesc(graph, *source.GetProducer(), source.GetProducerOutIndex(), target,
        inputIndex) == GRAPH_SUCCESS;
}

bool RestoreConvDescs(GNode &target, const FusionPlan &plan)
{
    TensorDesc biasDesc = plan.biasDesc;
    if (plan.biasMode == BiasMode::kConst && !plan.normalizedBiasShape.empty()) {
        biasDesc.SetShape(Shape(plan.normalizedBiasShape));
        biasDesc.SetOriginShape(Shape(plan.normalizedBiasShape));
    }
    // The Conv bias input follows the Conv/Tail output format convention used
    // by the production IR.  This adapts only the replacement descriptor; the
    // shared Const/Data/Variable source descriptor is never mutated.
    biasDesc.SetFormat(static_cast<Format>(GetPrimaryFormat(plan.convOutputDesc.GetFormat())));
    biasDesc.SetOriginFormat(plan.convOutputDesc.GetOriginFormat());
    return target.UpdateInputDesc(0, plan.xDesc) == GRAPH_SUCCESS &&
        target.UpdateInputDesc(1, plan.filterDesc) == GRAPH_SUCCESS &&
        target.UpdateInputDesc(kBiasInputIndex, biasDesc) == GRAPH_SUCCESS &&
        (!plan.hasOffsetW || target.UpdateInputDesc(kOffsetWInputIndex, plan.offsetWDesc) == GRAPH_SUCCESS) &&
        target.UpdateOutputDesc(0, plan.convOutputDesc) == GRAPH_SUCCESS;
}

} // namespace

std::vector<PatternUniqPtr> BiasaddConvFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    for (const auto &convType : kConvTypes) {
        for (const auto &tailType : kTailTypes) {
            patterns.emplace_back(MakeOrdinaryPattern(convType, tailType, false));
            patterns.emplace_back(MakeOrdinaryPattern(convType, tailType, true));
        }
    }
    patterns.emplace_back(MakeReshapePattern(false, false));
    patterns.emplace_back(MakeReshapePattern(false, true));
    patterns.emplace_back(MakeReshapePattern(true, false));
    patterns.emplace_back(MakeReshapePattern(true, true));
    patterns.erase(std::remove(patterns.begin(), patterns.end(), nullptr), patterns.end());
    return patterns;
}

bool BiasaddConvFusionPass::MeetRequirements(const std::unique_ptr<MatchResult> &matchResult)
{
    FusionPlan plan;
    return BuildPlan(matchResult, plan);
}

GraphUniqPtr BiasaddConvFusionPass::Replacement(const std::unique_ptr<MatchResult> &matchResult)
{
    FusionPlan plan;
    if (!BuildPlan(matchResult, plan)) {
        return nullptr;
    }
    std::vector<SubgraphInput> subgraphInputs;
    if (!GetBoundaryInputs(matchResult, subgraphInputs)) {
        return nullptr;
    }

    es::EsGraphBuilder builder("BiasaddConvFusionReplacement");
    std::vector<es::EsTensorHolder> boundaryTensors;
    boundaryTensors.reserve(subgraphInputs.size());
    std::vector<Shape> inputShapes;
    for (size_t index = 0; index < subgraphInputs.size(); ++index) {
        TensorDesc desc;
        if (!GetBoundaryInputDesc(subgraphInputs, static_cast<int32_t>(index), desc, true)) {
            return nullptr;
        }
        inputShapes.emplace_back(desc.GetShape());
        const std::string inputName = "input_" + std::to_string(index);
        boundaryTensors.emplace_back(builder.CreateInput(static_cast<int64_t>(index),
            inputName.c_str(), desc.GetDataType(), desc.GetFormat(),
            desc.GetShape().GetDims()));
    }
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    std::string sourceName;
    if (!GetNodeName(plan.convNode, sourceName)) {
        sourceName = "BiasaddConvFusionConv";
    }
    GNode targetConv = BuildConvNode(graph, plan.convType, sourceName);
    if (!Connect(*graph, boundaryTensors[plan.x.boundaryIndex], targetConv, 0) ||
        !Connect(*graph, boundaryTensors[plan.filter.boundaryIndex], targetConv, 1) ||
        !Connect(*graph, boundaryTensors[plan.bias.boundaryIndex], targetConv, kBiasInputIndex) ||
        (plan.hasOffsetW && !Connect(*graph, boundaryTensors[plan.offsetW.boundaryIndex], targetConv,
            kOffsetWInputIndex)) || !CopyConvAttrs(plan.convNode, targetConv, plan.convType) ||
        !RestoreConvDescs(targetConv, plan)) {
        return nullptr;
    }

    es::EsTensorHolder reshapeOutput;
    GNode targetReshape;
    if (plan.isReshapeMode && plan.exposeReshape) {
        targetReshape = BuildReshapeNode(graph, "BiasaddConvFusionReshape");
        if (!Connect(*graph, boundaryTensors[plan.bias.boundaryIndex], targetReshape, 0) ||
            !Connect(*graph, boundaryTensors[plan.shape.boundaryIndex], targetReshape, 1) ||
            !CopyReshapeAttrs(plan.reshapeNode, targetReshape) ||
            targetReshape.UpdateInputDesc(0, plan.biasDesc) != GRAPH_SUCCESS ||
            targetReshape.UpdateInputDesc(1, plan.shapeDesc) != GRAPH_SUCCESS ||
            targetReshape.UpdateOutputDesc(0, plan.reshapeOutputDesc) != GRAPH_SUCCESS) {
            return nullptr;
        }
        reshapeOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(targetReshape, 0));
    }

    const auto convOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(targetConv, 0));
    std::vector<es::EsTensorHolder> outputs = {convOutput};
    if (plan.isReshapeMode && plan.exposeReshape) {
        outputs.emplace_back(reshapeOutput);
    }
    auto replacement = builder.BuildAndReset(outputs);
    if (replacement == nullptr || GeUtils::InferShape(*replacement, inputShapes) != SUCCESS) {
        return nullptr;
    }

    // InferShape is required for the replacement graph, but it is not the
    // authority for a normalized C bias or for an externally visible R desc.
    // Restore the source descriptions after inference and before returning.
    if (!RestoreConvDescs(targetConv, plan)) {
        return nullptr;
    }
    if (plan.isReshapeMode && plan.exposeReshape &&
        (targetReshape.UpdateInputDesc(0, plan.biasDesc) != GRAPH_SUCCESS ||
         targetReshape.UpdateInputDesc(1, plan.shapeDesc) != GRAPH_SUCCESS ||
         targetReshape.UpdateOutputDesc(0, plan.reshapeOutputDesc) != GRAPH_SUCCESS)) {
        return nullptr;
    }
    return replacement;
}

REG_FUSION_PASS(BiasaddConvFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
