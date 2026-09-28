/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_mat_mul_fusion_pass.cpp
 * \brief the pass will effect if the graph pattern is as follows (DAV_3510 only supports the Relu fusion mode):
 *
 *   x1(fp16/bf16/fp32)  x2(fp16/bf16/fp32)  bias(optional)     x1   x2   bias(optional)
 *          +                  +                  +               +    +        +
 *          |                  |                  |               |    |        |
 *          +----> MatMulV3/BatchMatMulV3 <------+    ===>       +-> FusedMatMul <-+
 *                                 |                                   |
 *                                 v                                   v
 *                               Relu                                 out
 *                                 |
 *                                 v
 *                                out
 *
 * Notes:
 * 1. FP32 inputs only support the HF32 computation mode:
 *    - BatchMatMulV3 requires attr enable_hf32 = true.
 *    - MatMulV3 requires attr opImplMode & 0x40 (HF32_FLAG).
 * 2. Bias shape supports [N], [1, N] or empty, and the last dim of bias must be
 *    equal to the last dim of the matmul output.
 * 3. The matmul node must only output to the Relu node for direct fusion.
 * 4. Non-DAV_3510 platforms (fixpipe path) are not supported by this pass,
 *    they are still covered by the canndev built-in FusedMatMulFusionPass.
 */

#include "fused_mat_mul_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "common/op_graph/fusion_pass/matmul_fusion_utils_pass.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "platform/soc_spec.h"
#include "runtime/runtime/base.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;

namespace ops {
namespace {

constexpr char kPassName[] = "FusedMatMulFusionPass";
constexpr char kOpTypeMatMulV3[] = "MatMulV3";
constexpr char kOpTypeBatchMatMulV3[] = "BatchMatMulV3";
constexpr char kOpTypeRelu[] = "Relu";
constexpr char kFusedOpTypeRelu[] = "relu";
constexpr char kAttrEnableHf32[] = "enable_hf32";
constexpr char kAttrOpImplMode[] = "opImplMode";

constexpr int64_t kCaptureTensorIdxMatmul = 0;
constexpr int64_t kCaptureTensorIdxRelu = 1;
constexpr uint64_t kHf32Flag = 0x40UL;
constexpr uint32_t kMatmulCheckNumNoBias = 3;
constexpr uint32_t kMatmulCheckNumBias = 4;
constexpr size_t kBiasDimNumMax = 2;
constexpr size_t kMatmulDimNum = 2;
constexpr int64_t kBiasBroadcastMDim = 1;
constexpr int64_t kMaxMergedMDim = 0x7fffffffL; // INT32_MAX

// x1/x2/out/bias dtype must be one of the combinations below on DAV_3510.
const std::vector<std::vector<DataType>> kDav3510ReluSupportDtypes = {{DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16},
                                                                      {DT_BF16, DT_BF16, DT_BF16, DT_BF16},
                                                                      {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}};

const std::vector<Format> kMatmulFormatSupportList = {FORMAT_ND,    FORMAT_NCHW,  FORMAT_NHWC,
                                                      FORMAT_HWCN,  FORMAT_CHWN,  FORMAT_NDHWC,
                                                      FORMAT_NCDHW, FORMAT_DHWCN, FORMAT_DHWNC};

bool IsBatchMatMulV3Type(const GNode& node)
{
    AscendString nodeType;
    return node.GetType(nodeType) == GRAPH_SUCCESS && nodeType == kOpTypeBatchMatMulV3;
}

// DAV_3510 platform check: query npu arch from runtime first, then fall back to platform info.
bool IsDav3510Platform()
{
    constexpr uint32_t kNpuArchStrMaxLen = 32;
    char npuArchStr[kNpuArchStrMaxLen] = {0};
    if (rtGetSocSpec("version", "NpuArch", npuArchStr, kNpuArchStrMaxLen) == 0) {
        return std::string(npuArchStr) == std::to_string(static_cast<int32_t>(NpuArch::DAV_3510));
    }
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        OPS_LOG_W(kPassName, "Failed to get platform info."), return false);
    return platformInfo.soc_info.arch_type == static_cast<int32_t>(NpuArch::DAV_3510);
}

// Create a Relu node with CompliantNodeBuilder because Relu has no generated ES API in this repo.
es::EsTensorHolder CreateReluNode(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& x)
{
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto reluNode = es::CompliantNodeBuilder(graph)
                        .OpType(kOpTypeRelu)
                        .Name(kOpTypeRelu)
                        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
    OP_LOGE_IF(AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), reluNode, kX1InputIdx) !=
                   GRAPH_SUCCESS,
               es::EsTensorHolder(), kOpTypeRelu, "AddEdge for Relu input x failed.");
    auto* yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(reluNode, 0);
    return es::EsTensorHolder(yHolder);
}

PatternUniqPtr MakeReluPattern(const std::string& patternName, bool isBatch, bool hasBias)
{
    auto graphBuilder = EsGraphBuilder(patternName.c_str());
    auto x1 = graphBuilder.CreateInput(kX1InputIdx);
    auto x2 = graphBuilder.CreateInput(kX2InputIdx);
    EsTensorHolder bias = nullptr;
    if (hasBias) {
        bias = graphBuilder.CreateInput(kBiasInputIdx);
    }

    EsTensorHolder matmulOut = isBatch ? es::BatchMatMulV3(x1, x2, bias) : es::MatMulV3(x1, x2, bias);
    auto reluOut = CreateReluNode(graphBuilder, matmulOut);

    auto graph = graphBuilder.BuildAndReset({reluOut});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*matmulOut.GetProducer(), 0});
    pattern->CaptureTensor({*reluOut.GetProducer(), 0});
    return pattern;
}

bool GetCapturedNode(const std::unique_ptr<MatchResult>& matchResult, int64_t captureIdx, GNode& node)
{
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(captureIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor, index[%lld].", captureIdx), return false);
    node = nodeIo.node;
    return true;
}

// The matmul node must only output to the Relu node for direct fusion.
bool CheckMatmulOutputOnlyRelu(const GNode& matmulNode)
{
    auto outDataNodes = matmulNode.GetOutDataNodesAndPortIndexs(0);
    FUSION_PASS_CHECK(
        outDataNodes.size() != 1,
        OPS_LOG_D(kPassName, "Matmul must only output to Relu for direct fusion, out size[%zu].", outDataNodes.size()),
        return false);
    return true;
}

// DAV_3510 bias only supports [N], [1, N] or empty, and the last dim must be equal to output n dim.
bool CheckMatmulBiasShape(const GNode& matmulNode)
{
    TensorDesc biasDesc;
    FUSION_PASS_CHECK(matmulNode.GetInputDesc(kBiasInputIdx, biasDesc) != SUCCESS,
                      OPS_LOG_D(kPassName, "Failed to get bias input desc."), return false);
    const Shape biasShape = biasDesc.GetShape();
    const size_t biasDimNum = biasShape.GetDimNum();
    FUSION_PASS_CHECK(biasDimNum == 0, OPS_LOG_D(kPassName, "Scalar bias is not supported."), return false);
    FUSION_PASS_CHECK(biasDimNum > kBiasDimNumMax || (biasDimNum == kBiasDimNumMax && biasShape.GetDim(0) != 1),
                      OPS_LOG_D(kPassName, "DAV_3510 bias only supports [N], [1, N] or empty."), return false);

    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matmulNode.GetOutputDesc(0, outputDesc) != SUCCESS,
                      OPS_LOG_D(kPassName, "Failed to get matmul output desc."), return false);
    const Shape outputShape = outputDesc.GetShape();
    FUSION_PASS_CHECK(outputShape.GetDimNum() == 0,
                      OPS_LOG_D(kPassName, "Matmul output shape is empty, cannot check bias shape."), return false);

    const int64_t biasN = biasShape.GetDim(biasDimNum - 1);
    const int64_t outputN = outputShape.GetDim(outputShape.GetDimNum() - 1);
    FUSION_PASS_CHECK(
        biasN > 0 && outputN > 0 && biasN != outputN,
        OPS_LOG_D(kPassName, "Bias dim[%lld] must be equal to matmul output n dim[%lld].", biasN, outputN),
        return false);
    return true;
}

// FP32 FusedMatMul only supports the HF32 computation mode.
// MatMulV3 exposes opImplMode, while BatchMatMulV3 exposes enable_hf32 (aligned with canndev master).
bool GetEnableHf32FromMatmul(const GNode& matmulNode)
{
    int64_t opImplMode = 0;
    if (matmulNode.GetAttr(kAttrOpImplMode, opImplMode) == SUCCESS) {
        return (static_cast<uint64_t>(opImplMode) & kHf32Flag) != 0UL;
    }
    bool enableHf32 = false;
    (void)matmulNode.GetAttr(kAttrEnableHf32, enableHf32);
    return enableHf32;
}

// Whether the batch dims of x1/x2 are broadcast (different dim num or different batch dims).
bool IsBatchBroadcast(const Shape& x1Shape, const Shape& x2Shape)
{
    const size_t x1DimNum = x1Shape.GetDimNum();
    const size_t x2DimNum = x2Shape.GetDimNum();
    if (x1DimNum != x2DimNum) {
        return true;
    }
    for (size_t i = 0; i + kMatmulDimNum < x1DimNum; ++i) {
        if (x1Shape.GetDim(i) != x2Shape.GetDim(i)) {
            return true;
        }
    }
    return false;
}

bool IsUnknownShape(const Shape& shape)
{
    const auto dims = shape.GetDims();
    return std::any_of(dims.begin(), dims.end(),
                       [](const int64_t dim) { return dim == UNKNOWN_DIM || dim == UNKNOWN_DIM_NUM || dim < 0; });
}

// Whether the batch and m axis can be merged for the relu fusion on DAV_3510:
// x1 must not be transposed, the total batch of x2 must be 1, and the merged m
// must not exceed INT32_MAX. Dynamic dims are checked during FusedMatMul runtime tiling.
bool CanReluMergeBatchAndMAxis(const Shape& x1Shape, const Shape& x2Shape, bool transX1)
{
    const size_t x1DimNum = x1Shape.GetDimNum();
    const size_t x2DimNum = x2Shape.GetDimNum();
    if (transX1 || x1DimNum <= kMatmulDimNum || x2DimNum < kMatmulDimNum) {
        return false;
    }

    // MergeBatchAndMAxis requires the total batch of x2 to be 1.
    for (size_t i = 0; i + kMatmulDimNum < x2DimNum; ++i) {
        if (x2Shape.GetDim(i) != 1) {
            return false;
        }
    }

    // Dynamic dimensions are checked with their concrete values during FusedMatMul runtime tiling.
    if (IsUnknownShape(x1Shape)) {
        return true;
    }

    const int64_t mDim = x1Shape.GetDim(x1DimNum - kMatmulDimNum);
    if (mDim <= 0) {
        return false;
    }
    uint64_t mergedM = static_cast<uint64_t>(mDim);
    const uint64_t maxMergedM = static_cast<uint64_t>(kMaxMergedMDim);
    for (size_t i = 0; i + kMatmulDimNum < x1DimNum; ++i) {
        const int64_t batchDim = x1Shape.GetDim(i);
        if (batchDim <= 0 || static_cast<uint64_t>(batchDim) > maxMergedM / mergedM) {
            return false;
        }
        mergedM *= static_cast<uint64_t>(batchDim);
    }
    return true;
}

// DAV_3510: BatchMatMulV3 does not support batch broadcast fusion unless the batch and
// m axis can be merged. MatMulV3 has no batch dims and is not restricted (aligned with canndev master).
bool CheckMatmulShape(const GNode& matmulNode, bool transX1)
{
    if (!IsBatchMatMulV3Type(matmulNode)) {
        return true;
    }

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    FUSION_PASS_CHECK(matmulNode.GetInputDesc(kX1InputIdx, x1Desc) != SUCCESS ||
                          matmulNode.GetInputDesc(kX2InputIdx, x2Desc) != SUCCESS,
                      OPS_LOG_W(kPassName, "Failed to get matmul input desc."), return false);

    const Shape x1Shape = x1Desc.GetShape();
    const Shape x2Shape = x2Desc.GetShape();
    if (CanReluMergeBatchAndMAxis(x1Shape, x2Shape, transX1)) {
        return true;
    }

    FUSION_PASS_CHECK(IsBatchBroadcast(x1Shape, x2Shape),
                      OPS_LOG_D(kPassName, "DAV_3510 does not support batch broadcast fusion."), return false);
    return true;
}

bool CheckMatmulDtype(const GNode& matmulNode, bool hasBias)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matmulNode.GetInputDesc(kX1InputIdx, x1Desc) != SUCCESS ||
                          matmulNode.GetInputDesc(kX2InputIdx, x2Desc) != SUCCESS ||
                          matmulNode.GetOutputDesc(0, outputDesc) != SUCCESS,
                      OPS_LOG_W(kPassName, "Failed to get matmul input/output desc."), return false);

    std::vector<DataType> matmulDtypes = {x1Desc.GetDataType(), x2Desc.GetDataType(), outputDesc.GetDataType()};
    if (hasBias) {
        TensorDesc biasDesc;
        FUSION_PASS_CHECK(matmulNode.GetInputDesc(kBiasInputIdx, biasDesc) != SUCCESS,
                          OPS_LOG_W(kPassName, "Failed to get bias input desc."), return false);
        matmulDtypes.emplace_back(biasDesc.GetDataType());
    }

    const uint32_t compareSize = hasBias ? kMatmulCheckNumBias : kMatmulCheckNumNoBias;
    bool dtypeCheck = false;
    for (const auto& supportDtype : kDav3510ReluSupportDtypes) {
        if (std::equal(matmulDtypes.begin(), matmulDtypes.begin() + compareSize, supportDtype.begin())) {
            dtypeCheck = true;
            break;
        }
    }
    FUSION_PASS_CHECK(!dtypeCheck, OPS_LOG_D(kPassName, "Matmul dtype is not supported, no fusion."), return false);

    if (x1Desc.GetDataType() == DT_FLOAT) {
        FUSION_PASS_CHECK(!GetEnableHf32FromMatmul(matmulNode),
                          OPS_LOG_D(kPassName, "FP32 FusedMatMul only supports the HF32 computation mode."),
                          return false);
    }
    return true;
}

bool CheckMatmulFormat(const GNode& matmulNode)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    FUSION_PASS_CHECK(matmulNode.GetInputDesc(kX1InputIdx, x1Desc) != SUCCESS ||
                          matmulNode.GetInputDesc(kX2InputIdx, x2Desc) != SUCCESS,
                      OPS_LOG_W(kPassName, "Failed to get matmul input desc."), return false);

    FUSION_PASS_CHECK(std::find(kMatmulFormatSupportList.begin(), kMatmulFormatSupportList.end(), x1Desc.GetFormat()) ==
                          kMatmulFormatSupportList.end(),
                      OPS_LOG_D(kPassName, "X1's format is not supported, no fusion."), return false);
    FUSION_PASS_CHECK(std::find(kMatmulFormatSupportList.begin(), kMatmulFormatSupportList.end(), x2Desc.GetFormat()) ==
                          kMatmulFormatSupportList.end(),
                      OPS_LOG_D(kPassName, "X2's format is not supported, no fusion."), return false);
    return true;
}

bool GetTransposeAttrs(const GNode& matmulNode, bool& transX1, bool& transX2)
{
    // The ES builder skips setting an attr when it equals the IR default value, so a failed
    // GetAttr means the attr is absent and the default value (false) applies, same as canndev.
    const char* transStrX1 = IsBatchMatMulV3Type(matmulNode) ? kAttrAdjX1 : kAttrTransposeX1;
    const char* transStrX2 = IsBatchMatMulV3Type(matmulNode) ? kAttrAdjX2 : kAttrTransposeX2;
    if (matmulNode.GetAttr(transStrX1, transX1) != SUCCESS) {
        transX1 = false;
    }
    if (matmulNode.GetAttr(transStrX2, transX2) != SUCCESS) {
        transX2 = false;
    }
    return true;
}

void GetInputsInfo(const std::vector<SubgraphInput>& subgraphInputs, std::vector<Shape>& inputShapes,
                   std::vector<DataType>& inputDtypes, std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

} // namespace

std::vector<PatternUniqPtr> FusedMatMulFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patternGraphs;
    // DAV_3510 only supports the Relu fusion mode, patterns are split by op type and input count.
    patternGraphs.emplace_back(MakeReluPattern(std::string(kPassName) + "_MatMulV3_Relu_2in", false, false));
    patternGraphs.emplace_back(MakeReluPattern(std::string(kPassName) + "_MatMulV3_Relu_3in", false, true));
    patternGraphs.emplace_back(MakeReluPattern(std::string(kPassName) + "_BatchMatMulV3_Relu_2in", true, false));
    patternGraphs.emplace_back(MakeReluPattern(std::string(kPassName) + "_BatchMatMulV3_Relu_3in", true, true));
    return patternGraphs;
}

bool FusedMatMulFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Enter FusedMatMulFusionPass MeetRequirements.");
    FUSION_PASS_CHECK(!IsDav3510Platform(), OPS_LOG_D(kPassName, "Platform is not DAV_3510, skip fusion."),
                      return false);

    GNode matmulNode;
    FUSION_PASS_CHECK(!GetCapturedNode(matchResult, kCaptureTensorIdxMatmul, matmulNode),
                      OPS_LOG_E(kPassName, "Failed to get matmul node."), return false);
    GNode reluNode;
    FUSION_PASS_CHECK(!GetCapturedNode(matchResult, kCaptureTensorIdxRelu, reluNode),
                      OPS_LOG_E(kPassName, "Failed to get relu node."), return false);

    FUSION_PASS_CHECK(!CheckMatmulOutputOnlyRelu(matmulNode),
                      OPS_LOG_D(kPassName, "Matmul output check failed, no fusion."), return false);

    // Read transpose attrs first: a failed GetAttr means the attr is absent and the
    // IR default value (false) applies, which is enough for the shape check.
    bool transX1 = false;
    bool transX2 = false;
    (void)GetTransposeAttrs(matmulNode, transX1, transX2);

    FUSION_PASS_CHECK(!CheckMatmulShape(matmulNode, transX1),
                      OPS_LOG_D(kPassName, "Matmul shape not supported, no fusion."), return false);

    // Bias is the optional input at index 2, check whether it is actually connected.
    const bool hasBias = matmulNode.GetInDataNodesAndPortIndexs(kBiasInputIdx).first != nullptr;
    if (hasBias) {
        FUSION_PASS_CHECK(!CheckMatmulBiasShape(matmulNode),
                          OPS_LOG_D(kPassName, "Matmul bias shape not supported, no fusion."), return false);
    }

    FUSION_PASS_CHECK(!CheckMatmulDtype(matmulNode, hasBias),
                      OPS_LOG_D(kPassName, "Matmul dtype not supported, no fusion."), return false);

    FUSION_PASS_CHECK(!CheckMatmulFormat(matmulNode), OPS_LOG_D(kPassName, "Matmul format not supported, no fusion."),
                      return false);
    return true;
}

GraphUniqPtr FusedMatMulFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Enter FusedMatMulFusionPass Replacement.");
    GNode matmulNode;
    FUSION_PASS_CHECK(!GetCapturedNode(matchResult, kCaptureTensorIdxMatmul, matmulNode),
                      OPS_LOG_E(kPassName, "Failed to get matmul node in Replacement."), return nullptr);
    GNode reluNode;
    FUSION_PASS_CHECK(!GetCapturedNode(matchResult, kCaptureTensorIdxRelu, reluNode),
                      OPS_LOG_E(kPassName, "Failed to get relu node in Replacement."), return nullptr);

    bool transX1 = false;
    bool transX2 = false;
    FUSION_PASS_CHECK(!GetTransposeAttrs(matmulNode, transX1, transX2),
                      OPS_LOG_E(kPassName, "Get transpose attrs failed."), return nullptr);
    // Aligned with canndev: enable_hf32 is only read from the matmul node for the FP32
    // input, otherwise FusedMatMul keeps the default value (false).
    TensorDesc matmulX1Desc;
    FUSION_PASS_CHECK(matmulNode.GetInputDesc(kX1InputIdx, matmulX1Desc) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get matmul x1 desc."), return nullptr);
    const bool enableHf32 = (matmulX1Desc.GetDataType() == DT_FLOAT) ? GetEnableHf32FromMatmul(matmulNode) : false;

    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);
    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);
    FUSION_PASS_CHECK(inputDtypes.size() < kBaseNodeNum,
                      OPS_LOG_E(kPassName, "Subgraph inputs size[%zu] is invalid.", subgraphInputs.size()),
                      return nullptr);

    auto replaceGraphBuilder = EsGraphBuilder("replacement");
    auto rX1 = replaceGraphBuilder.CreateInput(kX1InputIdx, "x1", inputDtypes[0], inputFormats[0],
                                               inputShapes[0].GetDims());
    auto rX2 = replaceGraphBuilder.CreateInput(kX2InputIdx, "x2", inputDtypes[1], inputFormats[1],
                                               inputShapes[1].GetDims());
    EsTensorHolder rBias = nullptr;
    if (subgraphInputs.size() > kBiasInputIdx) {
        rBias = replaceGraphBuilder.CreateInput(kBiasInputIdx, "bias", inputDtypes[kBiasInputIdx],
                                                inputFormats[kBiasInputIdx], inputShapes[kBiasInputIdx].GetDims());
    }

    auto rY = es::FusedMatMul(rX1, rX2, rBias, nullptr, transX1, transX2, enableHf32, kFusedOpTypeRelu);

    // Update the descs of the FusedMatMul node: inputs inherit the matmul node's descs,
    // and the output inherits the relu node's output desc (relu keeps shape/dtype).
    // The target FusedMatMul infer-shape is not always registered in the runtime environment,
    // so the descs are set manually here (same as MatMulToMatmulV3FusionPass does).
    GNode fusedMatMulNode = *rY.GetProducer();
    TensorDesc matmulInputDesc;
    for (int64_t inputIdx = 0; inputIdx < static_cast<int64_t>(subgraphInputs.size()); inputIdx++) {
        if (matmulNode.GetInputDesc(inputIdx, matmulInputDesc) == GRAPH_SUCCESS) {
            fusedMatMulNode.UpdateInputDesc(inputIdx, matmulInputDesc);
        }
    }
    TensorDesc reluOutputDesc;
    FUSION_PASS_CHECK(reluNode.GetOutputDesc(0, reluOutputDesc) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get relu output desc."), return nullptr);
    fusedMatMulNode.UpdateOutputDesc(0, reluOutputDesc);

    FUSION_PASS_CHECK(!CopyOtherAttrs(matmulNode, fusedMatMulNode, kPassName),
                      OPS_LOG_E(kPassName, "Copy other attrs failed."), return nullptr);

    return replaceGraphBuilder.BuildAndReset({rY});
}

REG_FUSION_PASS(FusedMatMulFusionPass).Stage(GetCompatPassStage());

} // namespace ops
