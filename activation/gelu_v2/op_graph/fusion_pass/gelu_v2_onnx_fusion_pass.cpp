/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gelu_v2_onnx_fusion_pass.cpp
 * \brief GeluV2ONNXFusionPass
 *
 * Fusion pattern: fuse the onnx-style gelu formula into a single GeluV2 operator.
 *
 * erf scenario (approximate = "none"):
 *   gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
 * tanh scenario (approximate = "tanh"):
 *   gelu(x) = 0.5 * x * (1 + tanh(x * sqrt(2 / pi)))
 */

#include "securec.h"

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "common/inc/op_graph/cube_utils/cube_fp16_t.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/ge_utils.h"
#include "platform/platform_info.h"
#include "version/cann_version.h"

#include "gelu_v2_onnx_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
const std::string kPassName = "GeluV2ONNXFusionPass";
const std::string kTargetSocVersion = "Ascend950";

const char* const kOpTypeErf = "Erf";
const char* const kOpTypeTanh = "Tanh";
const char* const kOpTypeRealDiv = "RealDiv";
const char* const kOpTypeMul = "Mul";
const char* const kOpTypeAdd = "Add";

const char* const kApproximateNone = "none";
const char* const kApproximateTanh = "tanh";

// erf: x / sqrt(2); tanh: x / sqrt(pi / 2)
constexpr float kRealDivErfValue = 1.41421F;
constexpr float kRealDivTanhValue = 1.25331413731550F;
// erf: x * (1 / sqrt(2)); tanh: x * sqrt(2 / pi)
constexpr float kTrueDivErfValue = 0.70710678F;
constexpr float kTrueDivTanhValue = 0.7978845608F;
constexpr float kAddConstValue = 1.0F;
constexpr float kMulConstValue = 0.5F;
constexpr float kDivToleranceFp32 = 0.00001F;
constexpr float kDivToleranceFp16 = 0.001F;

// capture indexes, consistent with the CaptureTensor order in MakeGeluPattern
constexpr int64_t kCaptureDivIdx = 0;
constexpr int64_t kCaptureActIdx = 1;
constexpr int64_t kCaptureAddIdx = 2;
constexpr int64_t kCaptureMul0Idx = 3;
constexpr int64_t kCaptureMul1Idx = 4;

// x is the only boundary input, the scalar consts are pattern-internal Const nodes so the
// matched subgraph covers them and the replacement only needs one input for x
constexpr int64_t kPatternInputX = 0;
constexpr int64_t kScalarConstDim = 1;

constexpr int32_t kBinaryInputX1Idx = 0;
constexpr int32_t kBinaryInputX2Idx = 1;
constexpr int32_t kUnaryInputXIdx = 0;
constexpr int32_t kNodeOutputIdx = 0;

// order variant bits: add0/mul0/mul1 may swap their two inputs independently (Add/Mul are commutative)
constexpr int32_t kAddConstFirstBit = 0x1;
constexpr int32_t kMul0FirstBit = 0x2;
constexpr int32_t kMul1FirstBit = 0x4;
constexpr int32_t kOrderVariantCount = 0x8;

// V2 IR definition APIs (IrDefInputsV2/IrDefOutputsV2) use pimpl (IrInputDefV2) to avoid the ABI mismatch
// issues that V1 APIs have due to std::string layout differences. V2 is available since CANN 9.2.0.
#if defined(CANN_MAJOR) && defined(CANN_MINOR)
#define NN_HAS_V2_IR_API ((CANN_MAJOR > 9) || (CANN_MAJOR == 9 && CANN_MINOR >= 2))
#else
#define NN_HAS_V2_IR_API 0
#endif

// RealDiv/Mul/Erf/Tanh have no ES API in the ops-nn es packages, build them with CompliantNodeBuilder.
// Build a two-input one-output element-wise node (RealDiv/Mul/Add).
es::EsTensorHolder BuildBinaryNode(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& input0,
                                    const es::EsTensorHolder& input1, const char* opType)
{
    auto* cBuilder = graphBuilder.GetCGraphBuilder();
    OPS_ERR_IF(cBuilder == nullptr, OPS_LOG_E(kPassName.c_str(), "Get graph builder failed."),
               return es::EsTensorHolder());
    auto* graph = cBuilder->GetGraph();
    OPS_ERR_IF(graph == nullptr, OPS_LOG_E(kPassName.c_str(), "Get graph from builder failed."),
               return es::EsTensorHolder());
    GNode* producer0 = input0.GetProducer();
    GNode* producer1 = input1.GetProducer();
    if ((producer0 == nullptr) || (producer1 == nullptr)) {
        OPS_LOG_E(kPassName.c_str(), "Get producer of binary node inputs failed.");
        return es::EsTensorHolder();
    }
#if NN_HAS_V2_IR_API
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputsV2({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                     {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputsV2({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#else
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputs({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                   {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#endif
    ES_ASSERT_GRAPH_SUCCESS(es::AddEdgeAndUpdatePeerDesc(*graph, *producer0, input0.GetProducerOutIndex(),
                                                         node, kBinaryInputX1Idx));
    ES_ASSERT_GRAPH_SUCCESS(es::AddEdgeAndUpdatePeerDesc(*graph, *producer1, input1.GetProducerOutIndex(),
                                                         node, kBinaryInputX2Idx));
    return es::EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, kNodeOutputIdx));
}

// Build a one-input one-output element-wise node (Erf/Tanh).
es::EsTensorHolder BuildUnaryNode(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& input, const char* opType)
{
    auto* cBuilder = graphBuilder.GetCGraphBuilder();
    OPS_ERR_IF(cBuilder == nullptr, OPS_LOG_E(kPassName.c_str(), "Get graph builder failed."),
               return es::EsTensorHolder());
    auto* graph = cBuilder->GetGraph();
    OPS_ERR_IF(graph == nullptr, OPS_LOG_E(kPassName.c_str(), "Get graph from builder failed."),
               return es::EsTensorHolder());
    GNode* producer = input.GetProducer();
    if (producer == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "Get producer of unary node input failed.");
        return es::EsTensorHolder();
    }
#if NN_HAS_V2_IR_API
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputsV2({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputsV2({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#else
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#endif
    ES_ASSERT_GRAPH_SUCCESS(
        es::AddEdgeAndUpdatePeerDesc(*graph, *producer, input.GetProducerOutIndex(), node, kUnaryInputXIdx));
    return es::EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, kNodeOutputIdx));
}

bool IsTargetPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    const std::string soc = platformInfo.str_info.short_soc_version;
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s", soc.c_str());
    // whitelist with exact match: later soc versions must not enable this fusion implicitly
    OPS_ERR_IF(soc != kTargetSocVersion,
               OPS_LOG_D(kPassName.c_str(), "Platform is not supported, only support %s.",
                         kTargetSocVersion.c_str()),
               return false);
    return true;
}

// read the raw const tensor fed to node input[inputIdx], only succeeds when the input is const
bool ReadConstTensor(const GNode& node, const int32_t inputIdx, Tensor& constTensor)
{
    return node.GetInputConstData(inputIdx, constTensor) == GRAPH_SUCCESS;
}

// validate the const tensor is a fp32/fp16 scalar and parse its value
bool ParseScalarValue(const Tensor& constTensor, float& value, DataType& dtype)
{
    dtype = constTensor.GetTensorDesc().GetDataType();
    OPS_ERR_IF((dtype != DT_FLOAT) && (dtype != DT_FLOAT16),
               OPS_LOG_D(kPassName.c_str(), "Const dtype %d is not fp32/fp16.", static_cast<int32_t>(dtype)),
               return false);
    const std::vector<int64_t> dims = constTensor.GetTensorDesc().GetShape().GetDims();
    OPS_ERR_IF((!dims.empty()) && ((dims.size() != 1) || (dims[0] != 1)),
               OPS_LOG_D(kPassName.c_str(), "Const input must be scalar, but dims size is %zu.", dims.size()),
               return false);
    const uint8_t* dataPtr = constTensor.GetData();
    OPS_ERR_IF(dataPtr == nullptr, OPS_LOG_D(kPassName.c_str(), "Const tensor data is null."), return false);
    if (dtype == DT_FLOAT) {
        OPS_ERR_IF(constTensor.GetSize() < sizeof(float),
                   OPS_LOG_D(kPassName.c_str(), "Const tensor size %zu is too small for fp32.",
                             constTensor.GetSize()),
                   return false);
        float scalarValue = 0.0F;
        errno_t memRet = memcpy_s(&scalarValue, sizeof(float), dataPtr, sizeof(float));
        OP_LOGE_IF(memRet != EOK, false, kPassName.c_str(), "memcpy_s for fp32 const failed, ret=%d.", memRet);
        value = scalarValue;
    } else {
        OPS_ERR_IF(constTensor.GetSize() < sizeof(uint16_t),
                   OPS_LOG_D(kPassName.c_str(), "Const tensor size %zu is too small for fp16.",
                             constTensor.GetSize()),
                   return false);
        uint16_t fp16Bits = 0;
        errno_t memRet = memcpy_s(&fp16Bits, sizeof(uint16_t), dataPtr, sizeof(uint16_t));
        OP_LOGE_IF(memRet != EOK, false, kPassName.c_str(), "memcpy_s for fp16 const failed, ret=%d.", memRet);
        value = fp16_t(fp16Bits).ToFloat();
    }
    return true;
}

// the graph backend may return a fresh GNode wrapper per query, so the boundary node is identified
// by its name (unique inside one graph) instead of pointer equality
bool IsBoundaryInputNode(const GNode& node, const int32_t inputIdx, const char* boundaryNodeName)
{
    if ((boundaryNodeName == nullptr) || (boundaryNodeName[0] == '\0')) {
        return false;
    }
    const GNodePtr producer = node.GetInDataNodesAndPortIndexs(inputIdx).first;
    if (producer == nullptr) {
        return false;
    }
    AscendString producerName;
    if (producer->GetName(producerName) != SUCCESS) {
        return false;
    }
    return producerName == boundaryNodeName;
}

// the boundary x node feeds div input x1; return its name so const reads on the add/mul nodes can
// exclude x: when x itself is a Const node, its value must not be mistaken for the formula const.
// empty name means unresolved and disables the exclusion
std::string GetBoundaryInputName(const GNode& divNode)
{
    const GNodePtr xNode = divNode.GetInDataNodesAndPortIndexs(kBinaryInputX1Idx).first;
    AscendString nameStr;
    OPS_ERR_IF(xNode == nullptr, OPS_LOG_D(kPassName.c_str(), "Get boundary input node failed."), return "");
    OPS_ERR_IF(xNode->GetName(nameStr) != SUCCESS,
               OPS_LOG_D(kPassName.c_str(), "Get boundary input node name failed."), return "");
    return std::string(nameStr.GetString());
}

// legacy GetScalarFromOp behavior: prefer input x2, fall back to x1 only when x2 is not const.
// the boundary input x must be excluded: when x itself is a Const node, its value must not be
// mistaken for the pattern-internal const (e.g. the 0.5 const on mul0/mul1)
bool GetConstScalarFromBinaryOp(const GNode& node, const char* boundaryNodeName, float& value, DataType& dtype)
{
    Tensor constTensor;
    const int32_t inputIndexes[] = {kBinaryInputX2Idx, kBinaryInputX1Idx};
    for (const int32_t inputIdx : inputIndexes) {
        if (ReadConstTensor(node, inputIdx, constTensor) &&
            !IsBoundaryInputNode(node, inputIdx, boundaryNodeName)) {
            return ParseScalarValue(constTensor, value, dtype);
        }
    }
    return false;
}

float GetExpectedDivValue(const bool isTanh, const bool isTrueDiv)
{
    if (isTanh) {
        return isTrueDiv ? kTrueDivTanhValue : kRealDivTanhValue;
    }
    return isTrueDiv ? kTrueDivErfValue : kRealDivErfValue;
}

// check the node output is consumed exactly once and report a skip otherwise: an extra consumer
// outside the pattern would be broken by the replacement, as the whole matched subgraph is removed
bool CheckSingleConsumer(const GNode& node, const char* nodeDesc)
{
    OPS_ERR_IF(node.GetOutDataNodesAndPortIndexs(kNodeOutputIdx).size() != 1,
               OPS_LOG_D(kPassName.c_str(), "%s node has more than one consumer, skip fusion.", nodeDesc),
               return false);
    return true;
}

// the three planned gelu topologies, aligned with the legacy canndev pass:
// kRealDivMul0Const (family 1), kRealDivMul1Const (family 2), kTrueDivMul0Const (family 3)
enum class GeluTopology {
    kRealDivMul0Const,
    kRealDivMul1Const,
    kTrueDivMul0Const,
};

// build one pattern variant for one activation mode, one topology and one input-order variant.
// the orderVariant bits swap the two inputs of add0/mul0/mul1 independently (Add/Mul are commutative)
PatternUniqPtr MakeGeluPattern(const bool isTanh, const GeluTopology topology, const int32_t orderVariant)
{
    const bool isTrueDiv = (topology == GeluTopology::kTrueDivMul0Const);
    const bool mul1ConstFamily = (topology == GeluTopology::kRealDivMul1Const);
    const bool addConstFirst = (orderVariant & kAddConstFirstBit) != 0;
    const bool mul0First = (orderVariant & kMul0FirstBit) != 0;
    const bool mul1First = (orderVariant & kMul1FirstBit) != 0;
    const char* actType = isTanh ? kOpTypeTanh : kOpTypeErf;
    const char* divType = isTrueDiv ? kOpTypeMul : kOpTypeRealDiv;
    std::string patternName = kPassName + "_" + actType + "_" + divType +
                              (mul1ConstFamily ? "_Mul1Const" : "_Mul0Const") +
                              (addConstFirst ? "_AddConstFirst" : "_AddConstSecond") +
                              (mul0First ? "_Mul0First" : "_Mul0Second") +
                              (mul1First ? "_Mul1First" : "_Mul1Second");
    auto graphBuilder = es::EsGraphBuilder(patternName.c_str());
    auto x = graphBuilder.CreateInput(kPatternInputX);
    // the const values here only anchor the node type, the real values are validated in MeetRequirements
    auto divConst = graphBuilder.CreateConst(
        std::vector<float>{GetExpectedDivValue(isTanh, isTrueDiv)}, std::vector<int64_t>{kScalarConstDim});
    auto addConst = graphBuilder.CreateConst(std::vector<float>{kAddConstValue}, std::vector<int64_t>{kScalarConstDim});
    auto mulConst = graphBuilder.CreateConst(std::vector<float>{kMulConstValue}, std::vector<int64_t>{kScalarConstDim});

    // div0 keeps x on input 0 and the const on input 1, so RealDiv is never commutatively swapped
    auto div0 = BuildBinaryNode(graphBuilder, x, divConst, divType);
    auto act0 = BuildUnaryNode(graphBuilder, div0, actType);
    auto add0 = addConstFirst ? BuildBinaryNode(graphBuilder, addConst, act0, kOpTypeAdd)
                              : BuildBinaryNode(graphBuilder, act0, addConst, kOpTypeAdd);
    es::EsTensorHolder mul0;
    es::EsTensorHolder mul1;
    if (mul1ConstFamily) {
        // family 2: the 0.5 const sits on mul1, mul0 = x * add0
        mul0 = mul0First ? BuildBinaryNode(graphBuilder, add0, x, kOpTypeMul)
                         : BuildBinaryNode(graphBuilder, x, add0, kOpTypeMul);
        mul1 = mul1First ? BuildBinaryNode(graphBuilder, mulConst, mul0, kOpTypeMul)
                         : BuildBinaryNode(graphBuilder, mul0, mulConst, kOpTypeMul);
    } else {
        // family 1/3: the 0.5 const sits on mul0, mul1 = mul0 * add0
        mul0 = mul0First ? BuildBinaryNode(graphBuilder, mulConst, x, kOpTypeMul)
                         : BuildBinaryNode(graphBuilder, x, mulConst, kOpTypeMul);
        mul1 = mul1First ? BuildBinaryNode(graphBuilder, add0, mul0, kOpTypeMul)
                         : BuildBinaryNode(graphBuilder, mul0, add0, kOpTypeMul);
    }

    auto graph = graphBuilder.BuildAndReset({mul1});
    if (graph == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "Build pattern graph failed.");
        return nullptr;
    }
    GNode* divProducer = div0.GetProducer();
    GNode* actProducer = act0.GetProducer();
    GNode* addProducer = add0.GetProducer();
    GNode* mul0Producer = mul0.GetProducer();
    GNode* mul1Producer = mul1.GetProducer();
    if ((divProducer == nullptr) || (actProducer == nullptr) || (addProducer == nullptr) ||
        (mul0Producer == nullptr) || (mul1Producer == nullptr)) {
        OPS_LOG_E(kPassName.c_str(), "Get producer of pattern node failed.");
        return nullptr;
    }
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*divProducer, kNodeOutputIdx})
        .CaptureTensor({*actProducer, kNodeOutputIdx})
        .CaptureTensor({*addProducer, kNodeOutputIdx})
        .CaptureTensor({*mul0Producer, kNodeOutputIdx})
        .CaptureTensor({*mul1Producer, kNodeOutputIdx});
    return pattern;
}
// a failed pattern build must not break the whole pass, skip the null pattern and keep going
void AppendGeluPattern(std::vector<PatternUniqPtr>& patterns, PatternUniqPtr pattern)
{
    if (pattern != nullptr) {
        patterns.emplace_back(std::move(pattern));
    }
}

// append the three legacy topologies for one activation mode and one input-order variant
void AppendGeluPatterns(std::vector<PatternUniqPtr>& patterns, const bool isTanh, const int32_t orderVariant)
{
    AppendGeluPattern(patterns, MakeGeluPattern(isTanh, GeluTopology::kRealDivMul0Const, orderVariant));
    AppendGeluPattern(patterns, MakeGeluPattern(isTanh, GeluTopology::kRealDivMul1Const, orderVariant));
    AppendGeluPattern(patterns, MakeGeluPattern(isTanh, GeluTopology::kTrueDivMul0Const, orderVariant));
}

// matched nodes and derived variant flags extracted from a successful pattern match
struct MatchedNodes {
    GNode divNode;
    GNode actNode;
    GNode addNode;
    GNode mul0Node;
    GNode mul1Node;
    bool isTanh = false;
    bool isTrueDiv = false;
};

// fetch all captured nodes and their types from the match result
bool GetMatchedNodes(const std::unique_ptr<MatchResult>& matchResult, MatchedNodes& nodes)
{
    NodeIo divIo;
    NodeIo actIo;
    NodeIo addIo;
    NodeIo mul0Io;
    NodeIo mul1Io;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureDivIdx, divIo) != SUCCESS, false, kPassName.c_str(),
               "Get div node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureActIdx, actIo) != SUCCESS, false, kPassName.c_str(),
               "Get activation node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureAddIdx, addIo) != SUCCESS, false, kPassName.c_str(),
               "Get add node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureMul0Idx, mul0Io) != SUCCESS, false, kPassName.c_str(),
               "Get mul0 node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureMul1Idx, mul1Io) != SUCCESS, false, kPassName.c_str(),
               "Get mul1 node failed.");
    nodes.divNode = divIo.node;
    nodes.actNode = actIo.node;
    nodes.addNode = addIo.node;
    nodes.mul0Node = mul0Io.node;
    nodes.mul1Node = mul1Io.node;

    AscendString actType;
    OP_LOGE_IF(nodes.actNode.GetType(actType) != SUCCESS, false, kPassName.c_str(),
               "Get activation node type failed.");
    nodes.isTanh = (actType == kOpTypeTanh);
    AscendString divNodeType;
    OP_LOGE_IF(nodes.divNode.GetType(divNodeType) != SUCCESS, false, kPassName.c_str(),
               "Get div node type failed.");
    nodes.isTrueDiv = (divNodeType == kOpTypeMul);
    return true;
}

// input dtype must be fp32/fp16/bf16; legacy restriction: TrueDiv(Mul) input x must not be a scalar
bool CheckInputConstraints(const MatchedNodes& nodes)
{
    TensorDesc xDesc;
    OP_LOGE_IF(nodes.divNode.GetInputDesc(kBinaryInputX1Idx, xDesc) != SUCCESS, false, kPassName.c_str(),
               "Get x input desc failed.");
    const DataType xDtype = xDesc.GetDataType();
    OPS_ERR_IF((xDtype != DT_FLOAT) && (xDtype != DT_FLOAT16) && (xDtype != DT_BF16),
               OPS_LOG_D(kPassName.c_str(),
                         "Input dtype %d is not supported by GeluV2, only fp32/fp16/bf16 are supported.",
                         static_cast<int32_t>(xDtype)),
               return false);
    if (nodes.isTrueDiv) {
        const std::vector<int64_t> xDims = xDesc.GetShape().GetDims();
        OPS_ERR_IF(xDims.empty() || ((xDims.size() == 1) && (xDims[0] == 1)),
                   OPS_LOG_D(kPassName.c_str(), "TrueDiv input x must not be a scalar."), return false);
    }
    return true;
}

// each intermediate node must be consumed exactly once, otherwise fusion breaks other paths
bool CheckIntermediateConsumer(const MatchedNodes& nodes)
{
    return CheckSingleConsumer(nodes.divNode, "div") && CheckSingleConsumer(nodes.actNode, "activation") &&
           CheckSingleConsumer(nodes.addNode, "add") && CheckSingleConsumer(nodes.mul0Node, "mul0");
}

// validate the formula consts: div/add/mul const values must match the gelu formula
bool CheckFormulaConsts(const MatchedNodes& nodes)
{
    const std::string xNodeNameStr = GetBoundaryInputName(nodes.divNode);
    const char* xNodeName = xNodeNameStr.c_str();

    // div const: x / 1.41421 (erf) or x / 1.25331414 (tanh); x * 0.70710678 (erf) or x * 0.79788456 (tanh)
    float divValue = 0.0F;
    DataType divDtype = DT_UNDEFINED;
    Tensor divConstTensor;
    OPS_ERR_IF(!ReadConstTensor(nodes.divNode, kBinaryInputX2Idx, divConstTensor),
               OPS_LOG_D(kPassName.c_str(), "Cannot get div const input, skip fusion."), return false);
    OPS_ERR_IF(!ParseScalarValue(divConstTensor, divValue, divDtype),
               OPS_LOG_D(kPassName.c_str(), "Cannot parse div const scalar, skip fusion."), return false);
    const float divTolerance = (divDtype == DT_FLOAT) ? kDivToleranceFp32 : kDivToleranceFp16;
    const float expectedDivValue = GetExpectedDivValue(nodes.isTanh, nodes.isTrueDiv);
    OPS_ERR_IF(std::fabs(divValue - expectedDivValue) > divTolerance,
               OPS_LOG_D(kPassName.c_str(), "Div const value %f is not equal to expected %f, skip fusion.", divValue,
                         expectedDivValue),
               return false);

    // add const must be 1.0
    float addValue = 0.0F;
    DataType addDtype = DT_UNDEFINED;
    OPS_ERR_IF(!GetConstScalarFromBinaryOp(nodes.addNode, xNodeName, addValue, addDtype),
               OPS_LOG_D(kPassName.c_str(), "Cannot get const value from add node, skip fusion."), return false);
    OPS_ERR_IF(std::fabs(addValue - kAddConstValue) > std::numeric_limits<float>::epsilon(),
               OPS_LOG_D(kPassName.c_str(), "Add const value %f is not equal to 1.0, skip fusion.", addValue),
               return false);

    // 0.5 const lives on mul0 (family 1/3) or mul1 (family 2)
    float mulValue = 0.0F;
    DataType mulDtype = DT_UNDEFINED;
    if (GetConstScalarFromBinaryOp(nodes.mul0Node, xNodeName, mulValue, mulDtype)) {
        OPS_ERR_IF(std::fabs(mulValue - kMulConstValue) > std::numeric_limits<float>::epsilon(),
                   OPS_LOG_D(kPassName.c_str(), "Mul0 const value %f is not equal to 0.5, skip fusion.", mulValue),
                   return false);
    } else if (GetConstScalarFromBinaryOp(nodes.mul1Node, xNodeName, mulValue, mulDtype)) {
        OPS_ERR_IF(std::fabs(mulValue - kMulConstValue) > std::numeric_limits<float>::epsilon(),
                   OPS_LOG_D(kPassName.c_str(), "Mul1 const value %f is not equal to 0.5, skip fusion.", mulValue),
                   return false);
    } else {
        OPS_LOG_D(kPassName.c_str(), "Cannot get 0.5 const value from mul0 or mul1, skip fusion.");
        return false;
    }
    return true;
}
} // namespace

std::vector<PatternUniqPtr> GeluV2ONNXFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for GeluV2ONNXFusionPass");
    std::vector<PatternUniqPtr> patterns;
    for (bool isTanh : {false, true}) {
        for (int32_t orderVariant = 0; orderVariant < kOrderVariantCount; ++orderVariant) {
            AppendGeluPatterns(patterns, isTanh, orderVariant);
        }
    }
    return patterns;
}

bool GeluV2ONNXFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for GeluV2ONNXFusionPass");
    if (!IsTargetPlatform()) {
        return false;
    }

    MatchedNodes nodes;
    OP_LOGE_IF(!GetMatchedNodes(matchResult, nodes), false, kPassName.c_str(), "Get matched nodes failed.");

    if (!CheckInputConstraints(nodes)) {
        return false;
    }
    if (!CheckIntermediateConsumer(nodes)) {
        return false;
    }
    return CheckFormulaConsts(nodes);
}

GraphUniqPtr GeluV2ONNXFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for GeluV2ONNXFusionPass");
    NodeIo divIo;
    NodeIo actIo;
    NodeIo mul1Io;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureDivIdx, divIo) != SUCCESS, nullptr, kPassName.c_str(),
               "Get div node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureActIdx, actIo) != SUCCESS, nullptr, kPassName.c_str(),
               "Get activation node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureMul1Idx, mul1Io) != SUCCESS, nullptr, kPassName.c_str(),
               "Get mul1 node failed.");

    TensorDesc xDesc;
    OP_LOGE_IF(divIo.node.GetInputDesc(kBinaryInputX1Idx, xDesc) != SUCCESS, nullptr, kPassName.c_str(),
               "Get x input desc failed.");
    AscendString actType;
    OP_LOGE_IF(actIo.node.GetType(actType) != SUCCESS, nullptr, kPassName.c_str(),
               "Get activation node type failed.");
    const char* approximate = (actType == kOpTypeTanh) ? kApproximateTanh : kApproximateNone;

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto rX = replaceGraphBuilder.CreateInput(kPatternInputX, "x", xDesc.GetDataType(), xDesc.GetFormat(),
                                              xDesc.GetShape().GetDims());
    auto geluOutput = es::GeluV2(rX, approximate);

    GNode* geluProducer = geluOutput.GetProducer();
    OP_LOGE_IF(geluProducer == nullptr, nullptr, kPassName.c_str(), "Get gelu node producer failed.");
    GNode geluNode = *geluProducer;
    OP_LOGE_IF(geluNode.UpdateInputDesc(kUnaryInputXIdx, xDesc) != GRAPH_SUCCESS, nullptr, kPassName.c_str(),
               "Update gelu input desc failed.");
    TensorDesc outputDesc;
    OP_LOGE_IF(mul1Io.node.GetOutputDesc(kNodeOutputIdx, outputDesc) != SUCCESS, nullptr, kPassName.c_str(),
               "Get mul1 output desc failed.");
    OP_LOGE_IF(geluNode.UpdateOutputDesc(kNodeOutputIdx, outputDesc) != GRAPH_SUCCESS, nullptr, kPassName.c_str(),
               "Update gelu output desc failed.");

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({geluOutput});
    if (replaceGraph == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "Build replacement graph failed.");
        return nullptr;
    }
    if (GeUtils::InferShape(*replaceGraph, {xDesc.GetShape()}) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }
    return replaceGraph;
}

REG_FUSION_PASS(GeluV2ONNXFusionPass).Stage(CustomPassStage::kAfterInferShape);
} // namespace ops
