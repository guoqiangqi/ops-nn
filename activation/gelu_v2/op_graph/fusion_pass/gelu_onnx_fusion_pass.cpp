/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "common/inc/error_util.h"
#include "gelu_onnx_fusion_pass.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "version/cann_version.h"
#include "cube_utils/cube_fp16_t.h"
#include "../gelu_v2_proto.h"

#include <cmath>
#include <limits>
#include <string>

using namespace ge;
using namespace fe;
using namespace fusion;

#if defined(CANN_MAJOR) && defined(CANN_MINOR)
#define NN_HAS_V2_IR_API ((CANN_MAJOR > 9) || (CANN_MAJOR == 9 && CANN_MINOR >= 1))
#else
#define NN_HAS_V2_IR_API 0
#endif

namespace ops {
namespace {

// ===== Pass 标识 =====
const std::string kPassName = "GeluONNXFusionPass";

// ===== Erf 模式常量: gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2))) =====
constexpr float kErfRealDivConst = 1.41421f;       // sqrt(2), RealDiv 形式: x / sqrt(2)
constexpr float kErfTrueDivConst = 0.70710678f;    // 1/sqrt(2), TrueDiv(Mul) 形式: x * (1/sqrt(2))

// ===== Tanh 模式常量: gelu(x) = 0.5 * x * (1 + tanh(x * sqrt(2/pi))) =====
constexpr float kTanhRealDivConst = 1.2533141f;    // sqrt(pi/2), RealDiv 形式: x / sqrt(pi/2)
constexpr float kTanhTrueDivConst = 0.79788456f;   // sqrt(2/pi), TrueDiv(Mul) 形式: x * sqrt(2/pi)

// ===== 公共常量 =====
constexpr float kAddConstExpected = 1.0f;
constexpr float kMulConstExpected = 0.5f;
constexpr float kFloatTolerance = 0.00001f;
constexpr float kFp16Tolerance = 0.001f;
constexpr float kEpsilon = std::numeric_limits<float>::epsilon();

// ===== Capture 索引 =====
constexpr int64_t kCaptureDiv0Idx = 0;
constexpr int64_t kCaptureActIdx = 1;   // Erf 或 Tanh 节点
constexpr int64_t kCaptureAdd0Idx = 2;
constexpr int64_t kCaptureMul0Idx = 3;
constexpr int64_t kCaptureMul1Idx = 4;

// ===== 输入索引 =====
constexpr int32_t kFirstInputIdx = 0;
constexpr int32_t kSecondInputIdx = 1;
constexpr int32_t kGeluInputIdx = 0;
constexpr int32_t kGeluOutputIdx = 0;

// ===== Pattern 组合枚举 =====
enum class CaseType { kMul0HasConst, kMul1HasConst };
enum class ApproximateMode { kErf, kTanh };

// Pattern 循环位标志: 2^2 = 4 种 (addConstFirst × mulConstFirst)
constexpr int kConstOrderCombinationCount = 4;
constexpr int kAddConstFirstFlag = 1;
constexpr int kMulConstFirstFlag = 2;

// ===== GeluV2 属性 =====
constexpr const char* kGeluV2OpType = "GeluV2";
constexpr const char* kApproximateAttr = "approximate";
constexpr const char* kApproximateNone = "none";
constexpr const char* kApproximateTanh = "tanh";

// ===== 激活算子类型 =====
constexpr const char* kErfOpType = "Erf";
constexpr const char* kTanhOpType = "Tanh";

bool IsUnknownShape(const std::vector<int64_t>& dims)
{
    for (auto dim : dims) {
        if (dim < 0) {
            return true;
        }
    }
    return false;
}

bool IsScalarOrOne(const std::vector<int64_t>& dims)
{
    if (dims.empty()) {
        return true;
    }
    return dims.size() == 1 && dims[0] == 1;
}

bool GetScalarFromNodeInput(const GNode& node, int32_t inputIdx, float& value)
{
    Tensor constTensor;
    if (node.GetInputConstData(inputIdx, constTensor) != GRAPH_SUCCESS) {
        return false;
    }
    if (constTensor.GetData() == nullptr) {
        return false;
    }

    TensorDesc inputDesc;
    if (node.GetInputDesc(inputIdx, inputDesc) != GRAPH_SUCCESS) {
        return false;
    }

    auto dims = inputDesc.GetShape().GetDims();
    if (!dims.empty()) {
        if (IsUnknownShape(dims)) {
            return false;
        }
        if (!IsScalarOrOne(dims)) {
            return false;
        }
    }

    DataType dtype = inputDesc.GetDataType();
    if (dtype == DT_FLOAT) {
        value = *static_cast<const float*>(static_cast<const void*>(constTensor.GetData()));
    } else if (dtype == DT_FLOAT16) {
        const fp16_t* dataPtr = static_cast<const fp16_t*>(static_cast<const void*>(constTensor.GetData()));
        value = static_cast<float>(*dataPtr);
    } else {
        return false;
    }
    return true;
}

bool GetScalarFromNode(const GNode& node, float& value)
{
    if (GetScalarFromNodeInput(node, kSecondInputIdx, value)) {
        return true;
    }
    return GetScalarFromNodeInput(node, kFirstInputIdx, value);
}

es::EsTensorHolder BuildBinaryNode(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& input0,
                                   const es::EsTensorHolder& input1, const char* opType)
{
    auto* cBuilder = graphBuilder.GetCGraphBuilder();
    auto* graph = cBuilder->GetGraph();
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
    es::AddEdgeAndUpdatePeerDesc(*graph, *input0.GetProducer(), input0.GetProducerOutIndex(), node, kFirstInputIdx);
    es::AddEdgeAndUpdatePeerDesc(*graph, *input1.GetProducer(), input1.GetProducerOutIndex(), node, kSecondInputIdx);
    return es::EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, kGeluOutputIdx));
}

es::EsTensorHolder BuildUnaryNode(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& input,
                                  const char* opType)
{
    auto* cBuilder = graphBuilder.GetCGraphBuilder();
    auto* graph = cBuilder->GetGraph();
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
    es::AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, kFirstInputIdx);
    return es::EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, kGeluOutputIdx));
}

void SetGeluV2ApproximateAttr(GNode& geluNode, ApproximateMode mode)
{
    if (mode == ApproximateMode::kTanh) {
        AscendString attrName(kApproximateAttr);
        AscendString attrVal(kApproximateTanh);
        geluNode.SetAttr(attrName, attrVal);
    }
}

PatternUniqPtr MakePattern(bool isTrueDiv, CaseType caseType, bool addConstFirst,
                           bool mulConstFirst, ApproximateMode mode)
{
    std::string patternName = kPassName;
    patternName += (mode == ApproximateMode::kTanh) ? "_Tanh" : "_Erf";
    patternName += isTrueDiv ? "_TrueDiv" : "_RealDiv";
    patternName += (caseType == CaseType::kMul0HasConst) ? "_Mul0Const" : "_Mul1Const";
    patternName += addConstFirst ? "_AddConstFirst" : "_AddConstSecond";
    patternName += mulConstFirst ? "_MulConstFirst" : "_MulConstSecond";

    auto graphBuilder = es::EsGraphBuilder(patternName.c_str());
    auto x = graphBuilder.CreateInput(kFirstInputIdx, "x");
    auto constDiv = graphBuilder.CreateInput(kSecondInputIdx, "const_div");
    auto constAdd = graphBuilder.CreateInput(2, "const_add");
    auto constMul = graphBuilder.CreateInput(3, "const_mul");

    es::EsTensorHolder div0;
    if (isTrueDiv) {
        div0 = BuildBinaryNode(graphBuilder, x, constDiv, "Mul");
    } else {
        div0 = BuildBinaryNode(graphBuilder, x, constDiv, "RealDiv");
    }

    const char* actOpType = (mode == ApproximateMode::kTanh) ? kTanhOpType : kErfOpType;
    auto actNode = BuildUnaryNode(graphBuilder, div0, actOpType);
    auto add0 = addConstFirst ? BuildBinaryNode(graphBuilder, constAdd, actNode, "Add")
                              : BuildBinaryNode(graphBuilder, actNode, constAdd, "Add");

    es::EsTensorHolder mul0;
    es::EsTensorHolder mul1;
    if (caseType == CaseType::kMul0HasConst) {
        mul0 = mulConstFirst ? BuildBinaryNode(graphBuilder, constMul, x, "Mul")
                             : BuildBinaryNode(graphBuilder, x, constMul, "Mul");
        mul1 = BuildBinaryNode(graphBuilder, mul0, add0, "Mul");
    } else {
        mul0 = BuildBinaryNode(graphBuilder, x, add0, "Mul");
        mul1 = mulConstFirst ? BuildBinaryNode(graphBuilder, constMul, mul0, "Mul")
                             : BuildBinaryNode(graphBuilder, mul0, constMul, "Mul");
    }

    auto graph = graphBuilder.BuildAndReset({mul1});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*div0.GetProducer(), kGeluOutputIdx});
    pattern->CaptureTensor({*actNode.GetProducer(), kGeluOutputIdx});
    pattern->CaptureTensor({*add0.GetProducer(), kGeluOutputIdx});
    pattern->CaptureTensor({*mul0.GetProducer(), kGeluOutputIdx});
    pattern->CaptureTensor({*mul1.GetProducer(), kGeluOutputIdx});
    return pattern;
}

void AddPatternsForMode(std::vector<PatternUniqPtr>& patterns, bool addConstFirst,
                        bool mulConstFirst, ApproximateMode mode)
{
    patterns.emplace_back(MakePattern(false, CaseType::kMul0HasConst, addConstFirst, mulConstFirst, mode));
    patterns.emplace_back(MakePattern(false, CaseType::kMul1HasConst, addConstFirst, mulConstFirst, mode));
    patterns.emplace_back(MakePattern(true, CaseType::kMul0HasConst, addConstFirst, mulConstFirst, mode));
}

Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<Shape>& inputShapes)
{
    OPS_LOG_D(kPassName.c_str(), "Begin infershape for replacements.");
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

} // namespace

std::vector<PatternUniqPtr> GeluONNXFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for GeluONNXFusionPass");
    std::vector<PatternUniqPtr> patterns;
    for (int flags = 0; flags < kConstOrderCombinationCount; ++flags) {
        bool addConstFirst = (flags & kAddConstFirstFlag) != 0;
        bool mulConstFirst = (flags & kMulConstFirstFlag) != 0;
        AddPatternsForMode(patterns, addConstFirst, mulConstFirst, ApproximateMode::kErf);
        AddPatternsForMode(patterns, addConstFirst, mulConstFirst, ApproximateMode::kTanh);
    }
    return patterns;
}

bool GeluONNXFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for GeluONNXFusionPass");

    NodeIo div0Io;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kCaptureDiv0Idx, div0Io) != SUCCESS, false, kPassName.c_str(),
        "get div0 node failed.");
    NodeIo actIo;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kCaptureActIdx, actIo) != SUCCESS, false, kPassName.c_str(),
        "get activation node failed.");0
    NodeIo add0Io;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kCaptureAdd0Idx, add0Io) != SUCCESS, false, kPassName.c_str(),
        "get add0 node failed.");
    NodeIo mul0Io;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kCaptureMul0Idx, mul0Io) != SUCCESS, false, kPassName.c_str(),
        "get mul0 node failed.");
    NodeIo mul1Io;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kCaptureMul1Idx, mul1Io) != SUCCESS, false, kPassName.c_str(),
        "get mul1 node failed.");

    auto div0Node = div0Io.node;
    auto actNode = actIo.node;
    auto add0Node = add0Io.node;
    auto mul0Node = mul0Io.node;
    auto mul1Node = mul1Io.node;

    // 判断激活类型: Erf 或 Tanh
    AscendString actType;
    actNode.GetType(actType);
    bool isTanh = (actType == kTanhOpType);

    // 判断 div0 类型: RealDiv 或 Mul(TrueDiv)
    AscendString div0Type;
    div0Node.GetType(div0Type);
    bool isTrueDiv = (div0Type == "Mul");

    if (isTrueDiv) {
        TensorDesc input0Desc;
        div0Node.GetInputDesc(kFirstInputIdx, input0Desc);
        auto dims = input0Desc.GetShape().GetDims();
        if (dims.empty() || (dims.size() == 1 && dims[0] == 1)) {
            OPS_LOG_D(kPassName.c_str(), "TrueDiv input[0] is a scalar, not supported.");
            return false;
        }
    }

    // 校验 div0 常量值
    float div0Const = 0.0f;
    if (!GetScalarFromNode(div0Node, div0Const)) {
        OPS_LOG_D(kPassName.c_str(), "Cannot get const value from div0 node.");
        return false;
    }
    float div0Expected = isTrueDiv ?
        (isTanh ? kTanhTrueDivConst : kErfTrueDivConst) :
        (isTanh ? kTanhRealDivConst : kErfRealDivConst);

    TensorDesc div0Input1Desc;
    div0Node.GetInputDesc(kSecondInputIdx, div0Input1Desc);
    DataType div0ConstDtype = div0Input1Desc.GetDataType();
    float tolerance = (div0ConstDtype == DT_FLOAT) ? kFloatTolerance : kFp16Tolerance;
    if (std::fabs(div0Const - div0Expected) > tolerance) {
        OPS_LOG_D(kPassName.c_str(), "div0 const %f does not match expected %f.", div0Const, div0Expected);
        return false;
    }

    // 校验 add0 常量值
    float add0Const = 0.0f;
    if (!GetScalarFromNode(add0Node, add0Const)) {
        OPS_LOG_D(kPassName.c_str(), "Cannot get const value from add0 node.");
        return false;
    }
    if (std::fabs(add0Const - kAddConstExpected) > kEpsilon) {
        OPS_LOG_D(kPassName.c_str(), "add0 const %f does not match expected %f.", add0Const, kAddConstExpected);
        return false;
    }

    // 校验 mul0 或 mul1 常量值
    float mul0Const = 0.0f;
    bool mul0HasConst = GetScalarFromNode(mul0Node, mul0Const);
    if (mul0HasConst) {
        if (std::fabs(mul0Const - kMulConstExpected) > kEpsilon) {
            OPS_LOG_D(kPassName.c_str(), "mul0 const %f does not match expected %f.", mul0Const, kMulConstExpected);
            return false;
        }
    } else {
        float mul1Const = 0.0f;
        if (!GetScalarFromNode(mul1Node, mul1Const)) {
            OPS_LOG_D(kPassName.c_str(), "Cannot get const value from mul0 or mul1 node.");
            return false;
        }
        if (std::fabs(mul1Const - kMulConstExpected) > kEpsilon) {
            OPS_LOG_D(kPassName.c_str(), "mul1 const %f does not match expected %f.", mul1Const, kMulConstExpected);
            return false;
        }
    }

    return true;
}

GraphUniqPtr GeluONNXFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for GeluONNXFusionPass");
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    if (subgraphInputs.empty()) {
        OPS_LOG_E(kPassName.c_str(), "subgraphInputs is empty.");
        return nullptr;
    }

    // 判断激活模式
    NodeIo actIo;
    ApproximateMode mode = ApproximateMode::kErf;
    if (matchResult->GetCapturedTensor(kCaptureActIdx, actIo) == SUCCESS) {
        AscendString actType;
        actIo.node.GetType(actType);
        if (actType == kTanhOpType) {
            mode = ApproximateMode::kTanh;
        }
    }

    auto matchNodeX = subgraphInputs[kFirstInputIdx].GetAllInputs().at(kFirstInputIdx);
    TensorDesc xDesc;
    matchNodeX.node.GetInputDesc(matchNodeX.index, xDesc);
    auto xShape = xDesc.GetShape().GetDims();
    auto xDtype = xDesc.GetDataType();
    auto xFormat = xDesc.GetFormat();

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto rX = replaceGraphBuilder.CreateInput(kFirstInputIdx, "x", xDtype, xFormat, xShape);
    for (size_t i = 1u; i < subgraphInputs.size(); ++i) {
        auto matchNode = subgraphInputs[i].GetAllInputs().at(kFirstInputIdx);
        TensorDesc desc;
        matchNode.node.GetInputDesc(matchNode.index, desc);
        replaceGraphBuilder.CreateInput(static_cast<int64_t>(i), ("const_" + std::to_string(i)).c_str(),
                                        desc.GetDataType(), desc.GetFormat(), desc.GetShape().GetDims());
    }
    auto geluOutput = BuildUnaryNode(replaceGraphBuilder, rX, kGeluV2OpType);

    GNode geluNode = *geluOutput.GetProducer();
    SetGeluV2ApproximateAttr(geluNode, mode);

    TensorDesc geluInputDesc;
    geluNode.GetInputDesc(kGeluInputIdx, geluInputDesc);
    geluInputDesc.SetDataType(xDtype);
    geluInputDesc.SetShape(xDesc.GetShape());
    geluInputDesc.SetFormat(xFormat);
    geluNode.UpdateInputDesc(kGeluInputIdx, geluInputDesc);

    NodeIo mul1Io;
    if (matchResult->GetCapturedTensor(kCaptureMul1Idx, mul1Io) == SUCCESS) {
        TensorDesc mul1OutputDesc;
        mul1Io.node.GetOutputDesc(kGeluOutputIdx, mul1OutputDesc);
        TensorDesc geluOutputDesc;
        geluNode.GetOutputDesc(kGeluOutputIdx, geluOutputDesc);
        geluOutputDesc.SetFormat(mul1OutputDesc.GetFormat());
        geluNode.UpdateOutputDesc(kGeluOutputIdx, geluOutputDesc);
    }

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({geluOutput});

    std::vector<Shape> allInputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto mn = subgraphInput.GetAllInputs().at(kFirstInputIdx);
        TensorDesc desc;
        mn.node.GetInputDesc(mn.index, desc);
        allInputShapes.emplace_back(desc.GetShape());
    }
    if (InferShape(replaceGraph, allInputShapes) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Infershape failed, manually setting output desc.");
        TensorDesc geluOutputDesc;
        geluNode.GetOutputDesc(kGeluOutputIdx, geluOutputDesc);
        geluOutputDesc.SetDataType(xDtype);
        geluOutputDesc.SetShape(xDesc.GetShape());
        geluOutputDesc.SetFormat(xFormat);
        geluNode.UpdateOutputDesc(kGeluOutputIdx, geluOutputDesc);
    }
    return std::move(replaceGraph);
}

REG_FUSION_PASS(GeluONNXFusionPass).Stage(CustomPassStage::kCompatibleInherited);
} // namespace ops
