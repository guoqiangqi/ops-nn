/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_to_matmul_v3_fusion_pass.h"

#include <cstdint>
#include <string>
#include <vector>

#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "platform/platform_info.h"
#include "common/inc/error_util.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;

namespace ops {
namespace {

#define FUSION_PASS_CHECK(condition, log_func, return_expr)                                                            \
    static_assert(std::is_same<bool, std::decay<decltype(condition)>::type>::value, "condition should be bool");       \
    do {                                                                                                               \
        if (condition) {                                                                                               \
            log_func;                                                                                                  \
            return_expr;                                                                                               \
        }                                                                                                              \
    } while (0)

constexpr char kPassName[] = "MatMulToMatmulV3FusionPass";
constexpr int64_t kCaptureTensorIdx = 0;
constexpr int64_t kX1InputIdx = 0;
constexpr int64_t kX2InputIdx = 1;
constexpr int64_t kBiasInputIdx = 2;
constexpr int kBaseNodeNum = 2;
constexpr int32_t kV3InputNum = 4;
constexpr int32_t kV3OffsetWIdx = 3;
constexpr char kOpTypeMatMul[] = "MatMul";
constexpr char kOpTypeMatMulV2[] = "MatMulV2";
constexpr char kOpTypeBatchMatMul[] = "BatchMatMul";
constexpr char kOpTypeBatchMatMulV2[] = "BatchMatMulV2";

bool IsSupportL12BtBf16(const PlatformInfo& platformInfo)
{
    auto iter = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_l12bt");
    if (iter == platformInfo.ai_core_intrinsic_dtype_map.end()) {
        return false;
    }
    return std::find(iter->second.begin(), iter->second.end(), "bf16") != iter->second.end();
}

bool IsBatchMatMulType(const GNode& node)
{
    AscendString opType;
    node.GetType(opType);
    std::string typeStr = opType.GetString();
    return typeStr == kOpTypeBatchMatMul || typeStr == kOpTypeBatchMatMulV2;
}

bool CheckInputDtype(const GNode& nodeMatmul)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    nodeMatmul.GetInputDesc(kX1InputIdx, x1Desc);
    nodeMatmul.GetInputDesc(kX2InputIdx, x2Desc);
    DataType x1Dtype = x1Desc.GetDataType();
    DataType x2Dtype = x2Desc.GetDataType();
    const std::vector<DataType> allowedDtypes = {DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT8};
    return std::find(allowedDtypes.begin(), allowedDtypes.end(), x1Dtype) != allowedDtypes.end() &&
           std::find(allowedDtypes.begin(), allowedDtypes.end(), x2Dtype) != allowedDtypes.end();
}

bool CopyOtherAttrs(const GNode& matchedNode, GNode& v3Node)
{
    AscendString userLabel;
    if (matchedNode.GetAttr("_user_stream_label", userLabel) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_user_stream_label", userLabel) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _user_stream_label failed."), return false);
    }

    AscendString streamPriority;
    if (matchedNode.GetAttr("_user_stream_priority", streamPriority) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_user_stream_priority", streamPriority) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _user_stream_priority failed."), return false);
    }

    AscendString scopeId;
    if (matchedNode.GetAttr("_super_kernel_scope", scopeId) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_super_kernel_scope", scopeId) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _super_kernel_scope failed."), return false);
    }

    AscendString optionsValue;
    if (matchedNode.GetAttr("_super_kernel_options", optionsValue) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_super_kernel_options", optionsValue) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _super_kernel_options failed."), return false);
    }

    AscendString aicoreNum;
    if (matchedNode.GetAttr("_op_aicore_num", aicoreNum) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_op_aicore_num", aicoreNum) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _op_aicore_num failed."), return false);
    }

    AscendString vectorCoreNum;
    if (matchedNode.GetAttr("_op_vectorcore_num", vectorCoreNum) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(v3Node.SetAttr("_op_vectorcore_num", vectorCoreNum) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set _op_vectorcore_num failed."), return false);
    }

    return true;
}

void GetInputsInfo(const std::vector<ge::fusion::SubgraphInput>& subgraphInputs, std::vector<DataType>& inputDtypes)
{
    for (const auto& subgraphInput : subgraphInputs) {
        const auto& allInputs = subgraphInput.GetAllInputs();
        if (allInputs.empty()) {
            continue;
        }
        auto matchNode = allInputs[0];
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputDtypes.emplace_back(tensorDesc.GetDataType());
    }
}

PatternUniqPtr BuildMatMulLikePattern(const char* patternName, bool isMatMulV2, bool hasBias, bool hasOffsetW)
{
    auto graphBuilder = es::EsGraphBuilder(patternName);
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);

    es::EsTensorHolder y;
    if (isMatMulV2) {
        es::EsTensorHolder bias = nullptr;
        es::EsTensorHolder offsetW = nullptr;
        int inputIdx = 2;
        if (hasBias) {
            bias = graphBuilder.CreateInput(inputIdx++);
        }
        if (hasOffsetW) {
            offsetW = graphBuilder.CreateInput(inputIdx);
        }
        y = es::MatMulV2(x1, x2, bias, offsetW, false, false, 0);
    } else {
        es::EsTensorHolder bias = nullptr;
        if (hasBias) {
            bias = graphBuilder.CreateInput(2);
        }
        y = es::MatMul(x1, x2, bias, false, false);
    }

    auto graph = graphBuilder.BuildAndReset({y});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), kCaptureTensorIdx});
    return pattern;
}

PatternUniqPtr BuildBatchMatMulLikePattern(const char* patternName, bool isBatchMatMulV2, bool hasBias, bool hasOffsetW)
{
    auto graphBuilder = es::EsGraphBuilder(patternName);
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);

    es::EsTensorHolder y;
    if (isBatchMatMulV2) {
        es::EsTensorHolder bias = nullptr;
        es::EsTensorHolder offsetW = nullptr;
        int inputIdx = 2;
        if (hasBias) {
            bias = graphBuilder.CreateInput(inputIdx++);
        }
        if (hasOffsetW) {
            offsetW = graphBuilder.CreateInput(inputIdx);
        }
        y = es::BatchMatMulV2(x1, x2, bias, offsetW, false, false, 0);
    } else {
        y = es::BatchMatMul(x1, x2, false, false);
    }

    auto graph = graphBuilder.BuildAndReset({y});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), kCaptureTensorIdx});
    return pattern;
}

} // namespace

std::vector<PatternUniqPtr> MatMulToMatmulV3FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patternGraphs;
    patternGraphs.emplace_back(BuildMatMulLikePattern("pattern_matmul", false, false, false));
    patternGraphs.emplace_back(BuildMatMulLikePattern("pattern_matmul_bias", false, true, false));
    patternGraphs.emplace_back(BuildMatMulLikePattern("pattern_matmulv2", true, false, false));
    patternGraphs.emplace_back(BuildMatMulLikePattern("pattern_matmulv2_bias", true, true, false));
    patternGraphs.emplace_back(BuildMatMulLikePattern("pattern_matmulv2_offsetw", true, false, true));
    patternGraphs.emplace_back(BuildMatMulLikePattern("pattern_matmulv2_bias_offsetw", true, true, true));
    patternGraphs.emplace_back(BuildBatchMatMulLikePattern("pattern_batchmatmul", false, false, false));
    patternGraphs.emplace_back(BuildBatchMatMulLikePattern("pattern_batchmatmulv2", true, false, false));
    patternGraphs.emplace_back(BuildBatchMatMulLikePattern("pattern_batchmatmulv2_bias", true, true, false));
    patternGraphs.emplace_back(BuildBatchMatMulLikePattern("pattern_batchmatmulv2_offsetw", true, false, true));
    patternGraphs.emplace_back(BuildBatchMatMulLikePattern("pattern_batchmatmulv2_bias_offsetw", true, true, true));
    return patternGraphs;
}

bool MatMulToMatmulV3FusionPass::ValidateNodeInputs(const ge::GNode& matchedNode)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputTensor;
    FUSION_PASS_CHECK(matchedNode.GetInputDesc(kX1InputIdx, x1Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x1 input desc failed."), return false);
    FUSION_PASS_CHECK(matchedNode.GetInputDesc(kX2InputIdx, x2Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x2 input desc failed."), return false);
    FUSION_PASS_CHECK(matchedNode.GetOutputDesc(0, outputTensor) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get output desc failed."), return false);
    return true;
}

bool MatMulToMatmulV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulToMatmulV3FusionPass MeetRequirements.");
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor."), return false);
    GNode matchedNode = nodeIo.node;
    FUSION_PASS_CHECK(!ValidateNodeInputs(matchedNode), OPS_LOG_E(kPassName, "Validate node inputs failed."),
                      return false);

    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
                          SUCCESS,
                      OPS_LOG_D(kPassName, "Can't get platformInfo."), return false);

    bool supportL12btBf16 = IsSupportL12BtBf16(platformInfo);
    FUSION_PASS_CHECK(!supportL12btBf16, OPS_LOG_D(kPassName, "This fusion pass is not supported on this platform."),
                      return false);

    FUSION_PASS_CHECK(
        !CheckInputDtype(matchedNode),
        OPS_LOG_W(kPassName, "Input data type must be FP16, BF16, FP32 or INT8 when TransferOpTypeV1V2ToV3."),
        return false);

    return true;
}

std::unique_ptr<Graph> MatMulToMatmulV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor in Replacement."), return nullptr);
    GNode matchedNode = nodeIo.node;

    std::vector<ge::fusion::SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<DataType> inputDtypes;
    GetInputsInfo(subgraphInputs, inputDtypes);

    bool isBatch = IsBatchMatMulType(matchedNode);
    const char* transStrX1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transStrX2 = isBatch ? "adj_x2" : "transpose_x2";

    bool transX1 = false;
    bool transX2 = false;
    FUSION_PASS_CHECK(matchedNode.GetAttr(transStrX1, transX1) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get %s from node failed.", transStrX1), return nullptr);
    FUSION_PASS_CHECK(matchedNode.GetAttr(transStrX2, transX2) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get %s from node failed.", transStrX2), return nullptr);

    int64_t opImplModeEnum = 0;
    if (matchedNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) != SUCCESS) {
        OPS_LOG_D(kPassName, "Can't get opImplModeEnum.");
    }
    bool enableHf32 = (static_cast<uint64_t>(opImplModeEnum) & 0x40UL) != 0UL;

    bool haveBias = matchedNode.GetInputsSize() > kBaseNodeNum;
    int64_t offsetX = 0;

    FUSION_PASS_CHECK(inputDtypes.size() < kBaseNodeNum,
                      OPS_LOG_E(kPassName, "inputDtypes size[%zu] less than 2.", inputDtypes.size()), return nullptr);
    DataType x1Dtype = inputDtypes[0];
    DataType x2Dtype = inputDtypes[1];

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");

    TensorDesc matchedInputDesc;
    TensorDesc v3InputDesc[kV3InputNum];
    es::EsTensorHolder v3Input[kV3InputNum];
    int createIndex = 0;
    for (int32_t v3Idx = 0; v3Idx < kV3InputNum; v3Idx++) {
        if (matchedNode.GetInputDesc(v3Idx, matchedInputDesc) == GRAPH_SUCCESS) {
            v3InputDesc[v3Idx] = matchedInputDesc;
            v3Input[v3Idx] = replaceGraphBuilder.CreateInput(createIndex++);
        }
    }

    es::EsTensorHolder rX1ForV3 = v3Input[kX1InputIdx];
    es::EsTensorHolder rX2ForV3 = v3Input[kX2InputIdx];
    if (x1Dtype == DT_INT8 && x2Dtype != DT_INT8) {
        rX1ForV3 = es::Cast(v3Input[kX1InputIdx], static_cast<int64_t>(x2Dtype));
    } else if (x1Dtype != DT_INT8 && x2Dtype == DT_INT8) {
        rX2ForV3 = es::Cast(v3Input[kX2InputIdx], static_cast<int64_t>(x1Dtype));
    }

    es::EsTensorHolder rY;
    if (isBatch) {
        rY = es::BatchMatMulV3(rX1ForV3, rX2ForV3, v3Input[kBiasInputIdx], v3Input[kV3OffsetWIdx], transX1, transX2,
                               offsetX, enableHf32);
    } else {
        rY = es::MatMulV3(rX1ForV3, rX2ForV3, v3Input[kBiasInputIdx], v3Input[kV3OffsetWIdx], transX1, transX2, offsetX,
                          opImplModeEnum);
    }

    GNode v3Node = *rY.GetProducer();
    for (int32_t v3Idx = 0; v3Idx < kV3InputNum; v3Idx++) {
        if (matchedNode.GetInputDesc(v3Idx, matchedInputDesc) == GRAPH_SUCCESS) {
            v3Node.UpdateInputDesc(v3Idx, v3InputDesc[v3Idx]);
        }
    }

    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matchedNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get output tensor desc failed."), return nullptr);
    FUSION_PASS_CHECK(v3Node.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Update output tensor desc failed."), return nullptr);

    FUSION_PASS_CHECK(!CopyOtherAttrs(matchedNode, v3Node), OPS_LOG_E(kPassName, "Copy other attrs failed."),
                      return nullptr);

    return replaceGraphBuilder.BuildAndReset({rY});
}

REG_FUSION_PASS(MatMulToMatmulV3FusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops