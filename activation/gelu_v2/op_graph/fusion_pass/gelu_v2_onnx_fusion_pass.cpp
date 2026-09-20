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
 * tanh scenario (approximate = "tanh"), the full approximation matching the kernel:
 *   gelu(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
 */

#include "securec.h"

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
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

// fp32 representations of the gelu formula constants; onnx exports may carry truncated
// or fp16-quantized values, both are accepted by the tolerance in CheckFormulaConsts
constexpr float kRealDivErfValue = 1.41421356F;  // erf: inputX / sqrt(2)
constexpr float kTrueDivErfValue = 0.70710678F;  // erf: inputX * (1 / sqrt(2))
constexpr float kTanhBetaValue = 0.79788456F;    // tanh: sqrt(2 / pi), the beta factor
constexpr float kTanhKappaValue = 0.044715F;     // tanh: the kappa cubic coefficient
constexpr float kAddConstValue = 1.0F;
constexpr float kMulConstValue = 0.5F;
constexpr float kDivToleranceFp32 = 0.00001F;
constexpr float kDivToleranceFp16 = 0.001F;
// covers fp32 truncation (~1e-6) and fp16 quantization (~1.5e-5) of the small kappa value
constexpr float kKappaTolerance = 0.0001F;

// capture indexes, consistent with the CaptureTensor order in the pattern builders:
// both families capture activation/add/mul0/mul1 at 0-3, family specific nodes follow at 4+
constexpr int64_t kCaptureActivationIdx = 0;
constexpr int64_t kCaptureAddIdx = 1;
constexpr int64_t kCaptureMul0Idx = 2;
constexpr int64_t kCaptureMul1Idx = 3;
constexpr int64_t kCaptureDivIdx = 4; // erf family
constexpr int64_t kCaptureSquareMulIdx = 4;  // tanh family
constexpr int64_t kCaptureCubeMulIdx = 5;
constexpr int64_t kCaptureKappaMulIdx = 6;
constexpr int64_t kCaptureInnerAddIdx = 7;
constexpr int64_t kCaptureBetaMulIdx = 8;

// inputX is the only boundary input, the scalar consts are pattern-internal Const nodes so the
// matched subgraph covers them and the replacement only needs one input for inputX
constexpr int64_t kPatternInputX = 0;
constexpr int64_t kScalarConstDim = 1;

constexpr int32_t kBinaryInputX1Idx = 0;
constexpr int32_t kBinaryInputX2Idx = 1;
constexpr int32_t kUnaryInputXIdx = 0;
constexpr int32_t kNodeOutputIdx = 0;

// erf input-order variant bits: add/mul0/mul1 may swap their two inputs independently (Add/Mul are commutative)
constexpr int32_t kAddConstFirstBit = 0x1;
constexpr int32_t kMul0FirstBit = 0x2;
constexpr int32_t kMul1FirstBit = 0x4;
constexpr int32_t kOrderVariantCount = 0x8;

// tanh variant bits: the kappa/beta/one const positions, the 0.5 const family and the mul orders.
// cubeMul keeps the left-assoc order Mul(squareMul, inputX) and innerAdd keeps the reading order
// Add(inputX, kappaMul), matching the dominant export forms; other orders are extension points
constexpr int32_t kKappaConstFirstBit = 0x1;
constexpr int32_t kBetaConstFirstBit = 0x2;
constexpr int32_t kTanhAddConstFirstBit = 0x4;
constexpr int32_t kTanhMul1ConstFamilyBit = 0x8;
constexpr int32_t kTanhMul0FirstBit = 0x10;
constexpr int32_t kTanhMul1FirstBit = 0x20;
constexpr int32_t kTanhVariantCount = 0x40;

// V2 IR definition APIs (IrDefInputsV2/IrDefOutputsV2) use pimpl (IrInputDefV2) to avoid the ABI mismatch
// issues that V1 APIs have due to std::string layout differences. V2 is available since CANN 9.2.0.
#if defined(CANN_MAJOR) && defined(CANN_MINOR)
#define NN_HAS_V2_IR_API ((CANN_MAJOR > 9) || (CANN_MAJOR == 9 && CANN_MINOR >= 2))
#else
#define NN_HAS_V2_IR_API 0
#endif

// the outer mul chain variant: where the 0.5 const sits and the operand orders of both muls
struct OuterMulVariant {
    bool mul1ConstFamily = false; // 0.5 on mul1 (family 2) or mul0 (family 1/3)
    bool mul0First = false;       // the non-inputX operand of mul0 lands on x1
    bool mul1First = false;       // the non-mul0 operand of mul1 lands on x1
};

// wraps the pattern graph builder with the shared node construction helpers, so no helper
// signature needs to repeat the builder
struct GeluNodeFactory {
    ge::es::EsGraphBuilder& builder;

    // RealDiv/Mul/Erf/Tanh have no ES API in the ops-nn es packages, build them with
    // CompliantNodeBuilder. Build a two-input one-output element-wise node (RealDiv/Mul/Add)
    ge::es::EsTensorHolder BuildBinary(const ge::es::EsTensorHolder& input0, const ge::es::EsTensorHolder& input1,
                                       const char* opType) const
    {
        auto* cBuilder = builder.GetCGraphBuilder();
        OPS_ERR_IF(cBuilder == nullptr, OPS_LOG_E(kPassName.c_str(), "Get graph builder failed."),
                   return ge::es::EsTensorHolder());
        auto* graph = cBuilder->GetGraph();
        OPS_ERR_IF(graph == nullptr, OPS_LOG_E(kPassName.c_str(), "Get graph from builder failed."),
                   return ge::es::EsTensorHolder());
        ge::GNode* producer0 = input0.GetProducer();
        OPS_ERR_IF(producer0 == nullptr, OPS_LOG_E(kPassName.c_str(), "Get producer of binary node input 0 failed."),
                   return ge::es::EsTensorHolder());
        ge::GNode* producer1 = input1.GetProducer();
        OPS_ERR_IF(producer1 == nullptr, OPS_LOG_E(kPassName.c_str(), "Get producer of binary node input 1 failed."),
                   return ge::es::EsTensorHolder());
#if NN_HAS_V2_IR_API
        ge::GNode node = ge::es::CompliantNodeBuilder(graph)
                         .OpType(opType)
                         .Name(cBuilder->GenerateNodeName(opType).GetString())
                         .IrDefInputsV2({{"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                         {"x2", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                         .IrDefOutputsV2({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
#else
        ge::GNode node = ge::es::CompliantNodeBuilder(graph)
                         .OpType(opType)
                         .Name(cBuilder->GenerateNodeName(opType).GetString())
                         .IrDefInputs({{"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                       {"x2", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                         .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
#endif
        ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*graph, *producer0, input0.GetProducerOutIndex(),
                                                                 node, kBinaryInputX1Idx));
        ES_ASSERT_GRAPH_SUCCESS(ge::es::AddEdgeAndUpdatePeerDesc(*graph, *producer1, input1.GetProducerOutIndex(),
                                                                 node, kBinaryInputX2Idx));
        return ge::es::EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, kNodeOutputIdx));
    }

    // build a one-input one-output element-wise node (Erf/Tanh)
    ge::es::EsTensorHolder BuildUnary(const ge::es::EsTensorHolder& input, const char* opType) const
    {
        auto* cBuilder = builder.GetCGraphBuilder();
        OPS_ERR_IF(cBuilder == nullptr, OPS_LOG_E(kPassName.c_str(), "Get graph builder failed."),
                   return ge::es::EsTensorHolder());
        auto* graph = cBuilder->GetGraph();
        OPS_ERR_IF(graph == nullptr, OPS_LOG_E(kPassName.c_str(), "Get graph from builder failed."),
                   return ge::es::EsTensorHolder());
        ge::GNode* producer = input.GetProducer();
        OPS_ERR_IF(producer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get producer of unary node input failed."),
                   return ge::es::EsTensorHolder());
#if NN_HAS_V2_IR_API
        ge::GNode node = ge::es::CompliantNodeBuilder(graph)
                         .OpType(opType)
                         .Name(cBuilder->GenerateNodeName(opType).GetString())
                         .IrDefInputsV2({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                         .IrDefOutputsV2({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
#else
        ge::GNode node = ge::es::CompliantNodeBuilder(graph)
                         .OpType(opType)
                         .Name(cBuilder->GenerateNodeName(opType).GetString())
                         .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                         .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
#endif
        ES_ASSERT_GRAPH_SUCCESS(
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, *producer, input.GetProducerOutIndex(), node, kUnaryInputXIdx));
        return ge::es::EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, kNodeOutputIdx));
    }

    // build the outer two muls: mul0 = inputX * first, mul1 = mul0 * second, where {first, second} is
    // {mulConst, add} for family 1/3 (the 0.5 const on mul0) or {add, mulConst} for family 2
    // (the 0.5 const on mul1)
    std::pair<ge::es::EsTensorHolder, ge::es::EsTensorHolder> BuildOuterMulChain(
        const ge::es::EsTensorHolder& inputX, const ge::es::EsTensorHolder& add,
        const ge::es::EsTensorHolder& mulConst, const OuterMulVariant& variant) const
    {
        const ge::es::EsTensorHolder& first = variant.mul1ConstFamily ? add : mulConst;
        const ge::es::EsTensorHolder& second = variant.mul1ConstFamily ? mulConst : add;
        ge::es::EsTensorHolder mul0 = variant.mul0First ? BuildBinary(first, inputX, kOpTypeMul)
                                                        : BuildBinary(inputX, first, kOpTypeMul);
        ge::es::EsTensorHolder mul1 = variant.mul1First ? BuildBinary(second, mul0, kOpTypeMul)
                                                        : BuildBinary(mul0, second, kOpTypeMul);
        return {std::move(mul0), std::move(mul1)};
    }
};

bool IsTargetPlatform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    OP_LOGE_IF(
        fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != ge::SUCCESS,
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
bool ReadConstTensor(const ge::GNode& node, const int32_t inputIdx, ge::Tensor& constTensor)
{
    return node.GetInputConstData(inputIdx, constTensor) == ge::GRAPH_SUCCESS;
}

// validate the const tensor is a fp32/fp16 scalar and parse its value
bool ParseScalarValue(const ge::Tensor& constTensor, float& value, ge::DataType& dtype)
{
    dtype = constTensor.GetTensorDesc().GetDataType();
    OPS_ERR_IF((dtype != ge::DT_FLOAT) && (dtype != ge::DT_FLOAT16),
               OPS_LOG_D(kPassName.c_str(), "Const dtype %d is not fp32/fp16.", static_cast<int32_t>(dtype)),
               return false);
    const std::vector<int64_t> dims = constTensor.GetTensorDesc().GetShape().GetDims();
    OPS_ERR_IF((!dims.empty()) && ((dims.size() != 1) || (dims[0] != 1)),
               OPS_LOG_D(kPassName.c_str(), "Const input must be scalar, but dims size is %zu.", dims.size()),
               return false);
    const uint8_t* dataPtr = constTensor.GetData();
    OPS_ERR_IF(dataPtr == nullptr, OPS_LOG_D(kPassName.c_str(), "Const tensor data is null."), return false);
    if (dtype == ge::DT_FLOAT) {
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

// the graph backend may return a fresh ge::GNode wrapper per query, so the boundary node is identified
// by its name (unique inside one graph) instead of pointer equality
bool IsBoundaryInputNode(const ge::GNode& node, const int32_t inputIdx, const char* boundaryNodeName)
{
    if ((boundaryNodeName == nullptr) || (boundaryNodeName[0] == '\0')) {
        return false;
    }
    const ge::GNodePtr producer = node.GetInDataNodesAndPortIndexs(inputIdx).first;
    if (producer == nullptr) {
        return false;
    }
    ge::AscendString producerName;
    if (producer->GetName(producerName) != ge::SUCCESS) {
        return false;
    }
    return producerName == boundaryNodeName;
}

// the boundary inputX node feeds input 0 of the inputX carrier (div for erf, squareMul for tanh); return its name
// so const reads on the add/mul nodes can exclude inputX: when inputX itself is a Const node, its value
// must not be mistaken for the formula const. an empty name means unresolved and fails the fusion, so the
// const scans never run with the boundary exclusion silently disabled
std::string GetBoundaryInputName(const ge::GNode& xCarrierNode)
{
    const ge::GNodePtr xNode = xCarrierNode.GetInDataNodesAndPortIndexs(kBinaryInputX1Idx).first;
    ge::AscendString nameStr;
    OPS_ERR_IF(xNode == nullptr, OPS_LOG_D(kPassName.c_str(), "Get boundary input node failed."), return "");
    OPS_ERR_IF(xNode->GetName(nameStr) != ge::SUCCESS,
               OPS_LOG_D(kPassName.c_str(), "Get boundary input node name failed."), return "");
    return std::string(nameStr.GetString());
}

// legacy GetScalarFromOp behavior: prefer input x2, fall back to x1 only when x2 is not const.
// the boundary input must be excluded: when inputX itself is a Const node, its value must not be
// mistaken for the pattern-internal const (e.g. the 0.5 const on mul0/mul1)
bool GetConstScalarFromBinaryOp(const ge::GNode& node, const char* boundaryNodeName, float& value, ge::DataType& dtype)
{
    ge::Tensor constTensor;
    const int32_t inputIndexes[] = {kBinaryInputX2Idx, kBinaryInputX1Idx};
    for (const int32_t inputIdx : inputIndexes) {
        if (ReadConstTensor(node, inputIdx, constTensor) &&
            !IsBoundaryInputNode(node, inputIdx, boundaryNodeName)) {
            return ParseScalarValue(constTensor, value, dtype);
        }
    }
    return false;
}

float GetExpectedDivValue(const bool isTrueDiv)
{
    return isTrueDiv ? kTrueDivErfValue : kRealDivErfValue;
}

// check the node output is consumed exactly once and report a skip otherwise: an extra consumer
// outside the pattern would be broken by the replacement, as the whole matched subgraph is removed
bool CheckSingleConsumer(const ge::GNode& node, const char* nodeDesc)
{
    OPS_ERR_IF(node.GetOutDataNodesAndPortIndexs(kNodeOutputIdx).size() != 1,
               OPS_LOG_D(kPassName.c_str(), "%s node has more than one consumer, skip fusion.", nodeDesc),
               return false);
    return true;
}

// the three planned erf topologies, aligned with the legacy canndev pass:
// kRealDivMul0Const (family 1), kRealDivMul1Const (family 2), kTrueDivMul0Const (family 3)
enum class GeluTopology {
    kRealDivMul0Const,
    kRealDivMul1Const,
    kTrueDivMul0Const,
};

// capture activation/add/mul0/mul1 at indexes 0-3, shared by both pattern families
ge::fusion::PatternUniqPtr CaptureCommonNodes(std::unique_ptr<ge::Graph> graph, ge::GNode* activationProducer,
                                              ge::GNode* addProducer, ge::GNode* mul0Producer,
                                              ge::GNode* mul1Producer)
{
    auto pattern = std::make_unique<ge::fusion::Pattern>(std::move(*graph));
    pattern->CaptureTensor({*activationProducer, kNodeOutputIdx})
        .CaptureTensor({*addProducer, kNodeOutputIdx})
        .CaptureTensor({*mul0Producer, kNodeOutputIdx})
        .CaptureTensor({*mul1Producer, kNodeOutputIdx});
    return pattern;
}

// build one erf pattern variant: gelu(inputX) = 0.5 * inputX * (1 + erf(inputX / sqrt(2))).
// div keeps inputX on input 0 and the const on input 1, so RealDiv is never commutatively swapped
ge::fusion::PatternUniqPtr MakeGeluErfPattern(const GeluTopology topology, const int32_t orderVariant)
{
    const bool isTrueDiv = (topology == GeluTopology::kTrueDivMul0Const);
    const bool addConstFirst = (orderVariant & kAddConstFirstBit) != 0;
    OuterMulVariant outerVariant;
    outerVariant.mul1ConstFamily = (topology == GeluTopology::kRealDivMul1Const);
    outerVariant.mul0First = (orderVariant & kMul0FirstBit) != 0;
    outerVariant.mul1First = (orderVariant & kMul1FirstBit) != 0;
    const char* divType = isTrueDiv ? kOpTypeMul : kOpTypeRealDiv;
    std::string patternName = kPassName + "_Erf_" + divType +
                              (outerVariant.mul1ConstFamily ? "_Mul1Const" : "_Mul0Const") +
                              (addConstFirst ? "_AddConstFirst" : "_AddConstSecond") +
                              (outerVariant.mul0First ? "_Mul0First" : "_Mul0Second") +
                              (outerVariant.mul1First ? "_Mul1First" : "_Mul1Second");
    auto graphBuilder = ge::es::EsGraphBuilder(patternName.c_str());
    const GeluNodeFactory factory{graphBuilder};
    auto inputX = graphBuilder.CreateInput(kPatternInputX);
    // the const values here only anchor the node type, the real values are validated in MeetRequirements
    auto divConst = graphBuilder.CreateConst(
        std::vector<float>{GetExpectedDivValue(isTrueDiv)}, std::vector<int64_t>{kScalarConstDim});
    auto addConst = graphBuilder.CreateConst(std::vector<float>{kAddConstValue}, std::vector<int64_t>{kScalarConstDim});
    auto mulConst = graphBuilder.CreateConst(std::vector<float>{kMulConstValue}, std::vector<int64_t>{kScalarConstDim});

    auto div = factory.BuildBinary(inputX, divConst, divType);
    auto activation = factory.BuildUnary(div, kOpTypeErf);
    auto add = addConstFirst ? factory.BuildBinary(addConst, activation, kOpTypeAdd)
                              : factory.BuildBinary(activation, addConst, kOpTypeAdd);
    auto outer = factory.BuildOuterMulChain(inputX, add, mulConst, outerVariant);

    auto graph = graphBuilder.BuildAndReset({outer.second});
    OPS_ERR_IF(graph == nullptr, OPS_LOG_E(kPassName.c_str(), "Build pattern graph failed."), return nullptr);
    ge::GNode* divProducer = div.GetProducer();
    OPS_ERR_IF(divProducer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get div node producer failed."),
               return nullptr);
    ge::GNode* activationProducer = activation.GetProducer();
    OPS_ERR_IF(activationProducer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get activation node producer failed."),
               return nullptr);
    ge::GNode* addProducer = add.GetProducer();
    OPS_ERR_IF(addProducer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get add node producer failed."),
               return nullptr);
    ge::GNode* mul0Producer = outer.first.GetProducer();
    OPS_ERR_IF(mul0Producer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get mul0 node producer failed."),
               return nullptr);
    ge::GNode* mul1Producer = outer.second.GetProducer();
    OPS_ERR_IF(mul1Producer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get mul1 node producer failed."),
               return nullptr);
    auto pattern = CaptureCommonNodes(std::move(graph), activationProducer, addProducer, mul0Producer, mul1Producer);
    pattern->CaptureTensor({*divProducer, kNodeOutputIdx});
    return pattern;
}

// build one tanh pattern variant matching the kernel formula exactly:
// gelu(inputX) = 0.5 * inputX * (1 + tanh(beta * (inputX + kappa * inputX^3))), beta = sqrt(2/pi), kappa = 0.044715.
// squareMul = Mul(inputX, inputX), cubeMul = Mul(squareMul, inputX) (left-assoc) and innerAdd = Add(inputX, kappaMul)
// (reading order) are fixed to the dominant export forms; kappaMul/betaMul/add const positions
// and the outer orders vary per tanhVariant
ge::fusion::PatternUniqPtr MakeGeluTanhPattern(const int32_t tanhVariant)
{
    const bool kappaConstFirst = (tanhVariant & kKappaConstFirstBit) != 0;
    const bool betaConstFirst = (tanhVariant & kBetaConstFirstBit) != 0;
    const bool addConstFirst = (tanhVariant & kTanhAddConstFirstBit) != 0;
    OuterMulVariant outerVariant;
    outerVariant.mul1ConstFamily = (tanhVariant & kTanhMul1ConstFamilyBit) != 0;
    outerVariant.mul0First = (tanhVariant & kTanhMul0FirstBit) != 0;
    outerVariant.mul1First = (tanhVariant & kTanhMul1FirstBit) != 0;
    std::string patternName = kPassName + "_Tanh" +
                              (kappaConstFirst ? "_KappaFirst" : "_KappaSecond") +
                              (betaConstFirst ? "_BetaFirst" : "_BetaSecond") +
                              (addConstFirst ? "_AddConstFirst" : "_AddConstSecond") +
                              (outerVariant.mul1ConstFamily ? "_Mul1Const" : "_Mul0Const") +
                              (outerVariant.mul0First ? "_Mul0First" : "_Mul0Second") +
                              (outerVariant.mul1First ? "_Mul1First" : "_Mul1Second");
    auto graphBuilder = ge::es::EsGraphBuilder(patternName.c_str());
    const GeluNodeFactory factory{graphBuilder};
    auto inputX = graphBuilder.CreateInput(kPatternInputX);
    auto kappaConst = graphBuilder.CreateConst(std::vector<float>{kTanhKappaValue},
                                               std::vector<int64_t>{kScalarConstDim});
    auto betaConst = graphBuilder.CreateConst(std::vector<float>{kTanhBetaValue},
                                              std::vector<int64_t>{kScalarConstDim});
    auto addConst = graphBuilder.CreateConst(std::vector<float>{kAddConstValue}, std::vector<int64_t>{kScalarConstDim});
    auto mulConst = graphBuilder.CreateConst(std::vector<float>{kMulConstValue}, std::vector<int64_t>{kScalarConstDim});

    auto squareMul = factory.BuildBinary(inputX, inputX, kOpTypeMul);
    auto cubeMul = factory.BuildBinary(squareMul, inputX, kOpTypeMul);
    auto kappaMul = kappaConstFirst ? factory.BuildBinary(kappaConst, cubeMul, kOpTypeMul)
                                    : factory.BuildBinary(cubeMul, kappaConst, kOpTypeMul);
    auto innerAdd = factory.BuildBinary(inputX, kappaMul, kOpTypeAdd);
    auto betaMul = betaConstFirst ? factory.BuildBinary(betaConst, innerAdd, kOpTypeMul)
                                  : factory.BuildBinary(innerAdd, betaConst, kOpTypeMul);
    auto activation = factory.BuildUnary(betaMul, kOpTypeTanh);
    auto add = addConstFirst ? factory.BuildBinary(addConst, activation, kOpTypeAdd)
                              : factory.BuildBinary(activation, addConst, kOpTypeAdd);
    auto outer = factory.BuildOuterMulChain(inputX, add, mulConst, outerVariant);

    auto graph = graphBuilder.BuildAndReset({outer.second});
    OPS_ERR_IF(graph == nullptr, OPS_LOG_E(kPassName.c_str(), "Build pattern graph failed."), return nullptr);
    ge::GNode* activationProducer = activation.GetProducer();
    OPS_ERR_IF(activationProducer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get activation node producer failed."),
               return nullptr);
    ge::GNode* addProducer = add.GetProducer();
    OPS_ERR_IF(addProducer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get add node producer failed."),
               return nullptr);
    ge::GNode* mul0Producer = outer.first.GetProducer();
    OPS_ERR_IF(mul0Producer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get mul0 node producer failed."),
               return nullptr);
    ge::GNode* mul1Producer = outer.second.GetProducer();
    OPS_ERR_IF(mul1Producer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get mul1 node producer failed."),
               return nullptr);
    ge::GNode* squareMulProducer = squareMul.GetProducer();
    OPS_ERR_IF(squareMulProducer == nullptr,
               OPS_LOG_E(kPassName.c_str(), "Get square mul node producer failed."), return nullptr);
    ge::GNode* cubeMulProducer = cubeMul.GetProducer();
    OPS_ERR_IF(cubeMulProducer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get cube mul node producer failed."),
               return nullptr);
    ge::GNode* kappaMulProducer = kappaMul.GetProducer();
    OPS_ERR_IF(kappaMulProducer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get kappa mul node producer failed."),
               return nullptr);
    ge::GNode* innerAddProducer = innerAdd.GetProducer();
    OPS_ERR_IF(innerAddProducer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get inner add node producer failed."),
               return nullptr);
    ge::GNode* betaMulProducer = betaMul.GetProducer();
    OPS_ERR_IF(betaMulProducer == nullptr, OPS_LOG_E(kPassName.c_str(), "Get beta mul node producer failed."),
               return nullptr);
    auto pattern = CaptureCommonNodes(std::move(graph), activationProducer, addProducer, mul0Producer, mul1Producer);
    pattern->CaptureTensor({*squareMulProducer, kNodeOutputIdx})
        .CaptureTensor({*cubeMulProducer, kNodeOutputIdx})
        .CaptureTensor({*kappaMulProducer, kNodeOutputIdx})
        .CaptureTensor({*innerAddProducer, kNodeOutputIdx})
        .CaptureTensor({*betaMulProducer, kNodeOutputIdx});
    return pattern;
}
// a failed pattern build must not break the whole pass, skip the null pattern and keep going
void AppendGeluPattern(std::vector<ge::fusion::PatternUniqPtr>& patterns, ge::fusion::PatternUniqPtr pattern)
{
    if (pattern != nullptr) {
        patterns.emplace_back(std::move(pattern));
    }
}

// matched nodes and derived variant flags extracted from a successful pattern match;
// both families capture activation/add/mul0/mul1, the erf family adds div, the tanh family adds
// squareMul/cubeMul/kappaMul/innerAdd/betaMul from the full-formula inner chain
struct MatchedNodes {
    ge::GNode activationNode;
    ge::GNode addNode;
    ge::GNode mul0Node;
    ge::GNode mul1Node;
    bool isTanh = false;
    ge::GNode divNode; // erf family only
    bool isTrueDiv = false;
    ge::GNode squareMulNode; // tanh family only
    ge::GNode cubeMulNode;
    ge::GNode kappaMulNode;
    ge::GNode innerAddNode;
    ge::GNode betaMulNode;
};

// fetch the shared activation/add/mul0/mul1 nodes and dispatch on the activation type:
// Erf matches only erf patterns, Tanh matches only the full-formula tanh patterns
bool GetMatchedNodes(const std::unique_ptr<ge::fusion::MatchResult>& matchResult, MatchedNodes& nodes)
{
    ge::fusion::NodeIo activationIo;
    ge::fusion::NodeIo addIo;
    ge::fusion::NodeIo mul0Io;
    ge::fusion::NodeIo mul1Io;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureActivationIdx, activationIo) != ge::SUCCESS, false,
               kPassName.c_str(), "Get activation node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureAddIdx, addIo) != ge::SUCCESS, false, kPassName.c_str(),
               "Get add node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureMul0Idx, mul0Io) != ge::SUCCESS, false, kPassName.c_str(),
               "Get mul0 node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureMul1Idx, mul1Io) != ge::SUCCESS, false, kPassName.c_str(),
               "Get mul1 node failed.");
    nodes.activationNode = activationIo.node;
    nodes.addNode = addIo.node;
    nodes.mul0Node = mul0Io.node;
    nodes.mul1Node = mul1Io.node;

    ge::AscendString activationType;
    OP_LOGE_IF(nodes.activationNode.GetType(activationType) != ge::SUCCESS, false, kPassName.c_str(),
               "Get activation node type failed.");
    nodes.isTanh = (activationType == kOpTypeTanh);
    if (!nodes.isTanh) {
        ge::fusion::NodeIo divIo;
        OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureDivIdx, divIo) != ge::SUCCESS, false, kPassName.c_str(),
                   "Get div node failed.");
        nodes.divNode = divIo.node;
        ge::AscendString divNodeType;
        OP_LOGE_IF(nodes.divNode.GetType(divNodeType) != ge::SUCCESS, false, kPassName.c_str(),
                   "Get div node type failed.");
        nodes.isTrueDiv = (divNodeType == kOpTypeMul);
        return true;
    }
    ge::fusion::NodeIo squareMulIo;
    ge::fusion::NodeIo cubeMulIo;
    ge::fusion::NodeIo kappaMulIo;
    ge::fusion::NodeIo innerAddIo;
    ge::fusion::NodeIo betaMulIo;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureSquareMulIdx, squareMulIo) != ge::SUCCESS, false,
               kPassName.c_str(), "Get square mul node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureCubeMulIdx, cubeMulIo) != ge::SUCCESS, false, kPassName.c_str(),
               "Get cube mul node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureKappaMulIdx, kappaMulIo) != ge::SUCCESS, false, kPassName.c_str(),
               "Get kappa mul node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureInnerAddIdx, innerAddIo) != ge::SUCCESS, false, kPassName.c_str(),
               "Get inner add node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureBetaMulIdx, betaMulIo) != ge::SUCCESS, false, kPassName.c_str(),
               "Get beta mul node failed.");
    nodes.squareMulNode = squareMulIo.node;
    nodes.cubeMulNode = cubeMulIo.node;
    nodes.kappaMulNode = kappaMulIo.node;
    nodes.innerAddNode = innerAddIo.node;
    nodes.betaMulNode = betaMulIo.node;
    return true;
}

// input dtype must be fp32/fp16/bf16; legacy restriction: the TrueDiv(Mul) boundary input must
// not be a scalar. inputX is carried by div input 0 (erf) or squareMul input 0 (tanh,
// squareMul = Mul(inputX, inputX) so both ports are inputX)
bool CheckInputConstraints(const MatchedNodes& nodes)
{
    const ge::GNode& xCarrier = nodes.isTanh ? nodes.squareMulNode : nodes.divNode;
    ge::TensorDesc xDesc;
    OP_LOGE_IF(xCarrier.GetInputDesc(kBinaryInputX1Idx, xDesc) != ge::SUCCESS, false, kPassName.c_str(),
               "Get boundary input desc failed.");
    const ge::DataType xDtype = xDesc.GetDataType();
    OPS_ERR_IF((xDtype != ge::DT_FLOAT) && (xDtype != ge::DT_FLOAT16) && (xDtype != ge::DT_BF16),
               OPS_LOG_D(kPassName.c_str(),
                         "Input dtype %d is not supported by GeluV2, only fp32/fp16/bf16 are supported.",
                         static_cast<int32_t>(xDtype)),
               return false);
    if (!nodes.isTanh && nodes.isTrueDiv) {
        const std::vector<int64_t> xDims = xDesc.GetShape().GetDims();
        OPS_ERR_IF(xDims.empty() || ((xDims.size() == 1) && (xDims[0] == 1)),
                   OPS_LOG_D(kPassName.c_str(), "The TrueDiv boundary input must not be a scalar."), return false);
    }
    return true;
}

// each intermediate node must be consumed exactly once, otherwise fusion breaks other paths
bool CheckIntermediateConsumer(const MatchedNodes& nodes)
{
    if (nodes.isTanh) {
        return CheckSingleConsumer(nodes.squareMulNode, "square mul") &&
               CheckSingleConsumer(nodes.cubeMulNode, "cube mul") &&
               CheckSingleConsumer(nodes.kappaMulNode, "kappa mul") &&
               CheckSingleConsumer(nodes.innerAddNode, "inner add") &&
               CheckSingleConsumer(nodes.betaMulNode, "beta mul") &&
               CheckSingleConsumer(nodes.activationNode, "activation") &&
               CheckSingleConsumer(nodes.addNode, "add") && CheckSingleConsumer(nodes.mul0Node, "mul0");
    }
    return CheckSingleConsumer(nodes.divNode, "div") && CheckSingleConsumer(nodes.activationNode, "activation") &&
           CheckSingleConsumer(nodes.addNode, "add") && CheckSingleConsumer(nodes.mul0Node, "mul0");
}

// the add const must be 1.0 and the 0.5 const lives on mul0 (family 1/3) or mul1 (family 2),
// shared by both families; the boundary name excludes inputX when inputX itself is a Const node
bool CheckAddAndMulConsts(const MatchedNodes& nodes, const char* xNodeName)
{
    float addValue = 0.0F;
    ge::DataType addDtype = ge::DT_UNDEFINED;
    OPS_ERR_IF(!GetConstScalarFromBinaryOp(nodes.addNode, xNodeName, addValue, addDtype),
               OPS_LOG_D(kPassName.c_str(), "Cannot get const value from add node, skip fusion."), return false);
    OPS_ERR_IF(std::fabs(addValue - kAddConstValue) > std::numeric_limits<float>::epsilon(),
               OPS_LOG_D(kPassName.c_str(), "Add const value %f is not equal to 1.0, skip fusion.", addValue),
               return false);

    float mulValue = 0.0F;
    ge::DataType mulDtype = ge::DT_UNDEFINED;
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

// erf formula consts: div const + add 1.0 + mul 0.5
bool CheckErfFormulaConsts(const MatchedNodes& nodes)
{
    const std::string xNodeNameStr = GetBoundaryInputName(nodes.divNode);
    OPS_ERR_IF(xNodeNameStr.empty(),
               OPS_LOG_D(kPassName.c_str(), "Cannot resolve the erf boundary input name, skip fusion."),
               return false);
    const char* xNodeName = xNodeNameStr.c_str();

    // div const: inputX / sqrt(2) or inputX * (1 / sqrt(2))
    float divValue = 0.0F;
    ge::DataType divDtype = ge::DT_UNDEFINED;
    ge::Tensor divConstTensor;
    OPS_ERR_IF(!ReadConstTensor(nodes.divNode, kBinaryInputX2Idx, divConstTensor),
               OPS_LOG_D(kPassName.c_str(), "Cannot get div const input, skip fusion."), return false);
    OPS_ERR_IF(!ParseScalarValue(divConstTensor, divValue, divDtype),
               OPS_LOG_D(kPassName.c_str(), "Cannot parse div const scalar, skip fusion."), return false);
    const float divTolerance = (divDtype == ge::DT_FLOAT) ? kDivToleranceFp32 : kDivToleranceFp16;
    const float expectedDivValue = GetExpectedDivValue(nodes.isTrueDiv);
    OPS_ERR_IF(std::fabs(divValue - expectedDivValue) > divTolerance,
               OPS_LOG_D(kPassName.c_str(), "Div const value %f is not equal to expected %f, skip fusion.", divValue,
                         expectedDivValue),
               return false);
    return CheckAddAndMulConsts(nodes, xNodeName);
}

// tanh formula consts: kappa + beta + add 1.0 + mul 0.5.
// kappaMul's other input is the cubeMul op output and betaMul's other input is the innerAdd op output, so the const
// scans on both nodes are unambiguous and need no boundary exclusion
bool CheckTanhFormulaConsts(const MatchedNodes& nodes)
{
    const std::string xNodeNameStr = GetBoundaryInputName(nodes.squareMulNode);
    OPS_ERR_IF(xNodeNameStr.empty(),
               OPS_LOG_D(kPassName.c_str(), "Cannot resolve the tanh boundary input name, skip fusion."),
               return false);
    const char* xNodeName = xNodeNameStr.c_str();

    float kappaValue = 0.0F;
    ge::DataType kappaDtype = ge::DT_UNDEFINED;
    OPS_ERR_IF(!GetConstScalarFromBinaryOp(nodes.kappaMulNode, nullptr, kappaValue, kappaDtype),
               OPS_LOG_D(kPassName.c_str(), "Cannot get kappa const value, skip fusion."), return false);
    OPS_ERR_IF(std::fabs(kappaValue - kTanhKappaValue) > kKappaTolerance,
               OPS_LOG_D(kPassName.c_str(), "Kappa const value %f is not equal to expected %f, skip fusion.",
                         kappaValue, kTanhKappaValue),
               return false);

    float betaValue = 0.0F;
    ge::DataType betaDtype = ge::DT_UNDEFINED;
    OPS_ERR_IF(!GetConstScalarFromBinaryOp(nodes.betaMulNode, nullptr, betaValue, betaDtype),
               OPS_LOG_D(kPassName.c_str(), "Cannot get beta const value, skip fusion."), return false);
    const float betaTolerance = (betaDtype == ge::DT_FLOAT) ? kDivToleranceFp32 : kDivToleranceFp16;
    OPS_ERR_IF(std::fabs(betaValue - kTanhBetaValue) > betaTolerance,
               OPS_LOG_D(kPassName.c_str(), "Beta const value %f is not equal to expected %f, skip fusion.",
                         betaValue, kTanhBetaValue),
               return false);
    return CheckAddAndMulConsts(nodes, xNodeName);
}

// validate the formula consts against the gelu formula, dispatched by the activation family
bool CheckFormulaConsts(const MatchedNodes& nodes)
{
    if (nodes.isTanh) {
        return CheckTanhFormulaConsts(nodes);
    }
    return CheckErfFormulaConsts(nodes);
}
} // namespace

// The ES pattern matcher compares input ports strictly and provides no commutative-operand
// matching (PatternMatcherConfig only offers const-value and IR-attr matching, both
// binary-exact), so every export order of the commutative Add/Mul nodes must be enumerated
// as an explicit pattern variant. The erf formula keeps the three legacy topologies times 8
// input-order variants = 24 patterns; the tanh formula matches the kernel's full approximation
// 0.5*inputX*(1+tanh(beta*(inputX+kappa*inputX^3))) with 64 variants (kappa/beta/one const positions, the 0.5
// family and the outer mul orders), 88 patterns in total. Const values are deliberately not
// matched at pattern level; they are validated with tolerance in MeetRequirements instead.
std::vector<ge::fusion::PatternUniqPtr> GeluV2ONNXFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for GeluV2ONNXFusionPass");
    std::vector<ge::fusion::PatternUniqPtr> patterns;
    for (int32_t orderVariant = 0; orderVariant < kOrderVariantCount; ++orderVariant) {
        AppendGeluPattern(patterns, MakeGeluErfPattern(GeluTopology::kRealDivMul0Const, orderVariant));
        AppendGeluPattern(patterns, MakeGeluErfPattern(GeluTopology::kRealDivMul1Const, orderVariant));
        AppendGeluPattern(patterns, MakeGeluErfPattern(GeluTopology::kTrueDivMul0Const, orderVariant));
    }
    for (int32_t tanhVariant = 0; tanhVariant < kTanhVariantCount; ++tanhVariant) {
        AppendGeluPattern(patterns, MakeGeluTanhPattern(tanhVariant));
    }
    return patterns;
}

bool GeluV2ONNXFusionPass::MeetRequirements(const std::unique_ptr<ge::fusion::MatchResult>& matchResult)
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

ge::fusion::GraphUniqPtr GeluV2ONNXFusionPass::Replacement(const std::unique_ptr<ge::fusion::MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for GeluV2ONNXFusionPass");
    ge::fusion::NodeIo xCarrierIo;
    ge::fusion::NodeIo activationIo;
    ge::fusion::NodeIo mul1Io;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureDivIdx, xCarrierIo) != ge::SUCCESS, nullptr,
               kPassName.c_str(), "Get inputX carrier node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureActivationIdx, activationIo) != ge::SUCCESS, nullptr,
               kPassName.c_str(), "Get activation node failed.");
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureMul1Idx, mul1Io) != ge::SUCCESS, nullptr, kPassName.c_str(),
               "Get mul1 node failed.");

    ge::TensorDesc xDesc;
    OP_LOGE_IF(xCarrierIo.node.GetInputDesc(kBinaryInputX1Idx, xDesc) != ge::SUCCESS, nullptr, kPassName.c_str(),
               "Get boundary input desc failed.");
    ge::AscendString activationType;
    OP_LOGE_IF(activationIo.node.GetType(activationType) != ge::SUCCESS, nullptr, kPassName.c_str(),
               "Get activation node type failed.");
    const char* approximate = (activationType == kOpTypeTanh) ? kApproximateTanh : kApproximateNone;

    auto replaceGraphBuilder = ge::es::EsGraphBuilder("replacement");
    auto inputX = replaceGraphBuilder.CreateInput(kPatternInputX, "x", xDesc.GetDataType(), xDesc.GetFormat(),
                                              xDesc.GetShape().GetDims());
    auto geluOutput = ge::es::GeluV2(inputX, approximate);

    ge::GNode* geluProducer = geluOutput.GetProducer();
    OP_LOGE_IF(geluProducer == nullptr, nullptr, kPassName.c_str(), "Get gelu node producer failed.");
    ge::GNode geluNode = *geluProducer;
    OP_LOGE_IF(geluNode.UpdateInputDesc(kUnaryInputXIdx, xDesc) != ge::GRAPH_SUCCESS, nullptr, kPassName.c_str(),
               "Update gelu input desc failed.");
    ge::TensorDesc outputDesc;
    OP_LOGE_IF(mul1Io.node.GetOutputDesc(kNodeOutputIdx, outputDesc) != ge::SUCCESS, nullptr, kPassName.c_str(),
               "Get mul1 output desc failed.");
    OP_LOGE_IF(geluNode.UpdateOutputDesc(kNodeOutputIdx, outputDesc) != ge::GRAPH_SUCCESS, nullptr, kPassName.c_str(),
               "Update gelu output desc failed.");

    ge::fusion::GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({geluOutput});
    OPS_ERR_IF(replaceGraph == nullptr, OPS_LOG_E(kPassName.c_str(), "Build replacement graph failed."),
               return nullptr);
    OPS_ERR_IF(ge::GeUtils::InferShape(*replaceGraph, {xDesc.GetShape()}) != ge::SUCCESS,
               OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed."), return nullptr);
    return replaceGraph;
}

REG_FUSION_PASS(GeluV2ONNXFusionPass).Stage(ge::CustomPassStage::kAfterInferShape);
} // namespace ops
