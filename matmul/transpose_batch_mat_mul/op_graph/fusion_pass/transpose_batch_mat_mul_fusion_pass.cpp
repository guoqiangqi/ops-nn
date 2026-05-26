/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "transpose_batch_mat_mul_fusion_pass.h"
#include "common/inc/error_util.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
const char  TRANSPOSE_BATCH_MATMUL_PASS_NAME[] = "TransposeBatchMatMulFusionPass";
const std::string TRANSPOSE_BATCH_MATMUL_OP_TYPE = "BatchMatMul";
const std::string TRANSPOSE_BATCH_MATMUL_OP_TYPE_V2 = "BatchMatMulV2";
const int32_t TRANSPOSE_BATCH_MATMUL_CAPTURE_TENSOR_INDEX = 0;
const uint64_t TRANSPOSE_BATCH_MATMUL_BLOCK_BYTE_SIZE = 32;
const uint64_t TRANSPOSE_BATCH_MATMUL_BASIC_BLOCK_SIZE_16 = 16;
const uint64_t TRANSPOSE_BATCH_MATMUL_BLOCK_SIZE_256 = 256;
const uint64_t TRANSPOSE_BATCH_MATMUL_FLOAT32_SIZE = 4;
const uint64_t TRANSPOSE_BATCH_MATMUL_FLOAT16_SIZE = 2;
const uint64_t TRANSPOSE_BATCH_MATMUL_DOUBLE_SIZE = 2;
const uint64_t TRANSPOSE_BATCH_MATMUL_DIM_TWO = 2;
const int32_t TRANSPOSE_BATCH_MATMUL_INPUT_SIZE_WITHOUT_BIAS = 2;
const uint64_t TRANSPOSE_BATCH_MATMUL_MIN_BATCH_SIZE = 128;
const std::vector<int64_t> TRANSPOSE_BATCH_MATMUL_PERM_012 = {0, 1, 2};
const std::vector<int64_t> TRANSPOSE_BATCH_MATMUL_PERM_102 = {1, 0, 2};
const std::vector<int64_t> TRANSPOSE_BATCH_MATMUL_PERM_021 = {0, 2, 1};
const int32_t TRANSPOSE_BATCH_MATMUL_PATTERN1_INPUT_DIM = 3;
const int32_t TRANSPOSE_BATCH_MATMUL_PATTERN2_INPUT_DIM = 4;
}

#define FUSION_PASS_CHECK(condition, log_func, return_expr)                                                      \
    static_assert(std::is_same<bool, std::decay<decltype(condition)>::type>::value, "condition should be bool"); \
    do {                                                                                                         \
        if (condition) {                                                                                         \
            log_func;                                                                                            \
            return_expr;                                                                                         \
        }                                                                                                        \
    } while (0)

std::string TransposeBatchMatMulFusionPass::GetPlatform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
                      platformInfo, optionalInfo) != SUCCESS,
                      OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Get platform_info failed."),
                      return "");
    return platformInfo.str_info.short_soc_version;
}

bool TransposeBatchMatMulFusionPass::IsTargetPlatform()
{
    currentPlatform_ = GetPlatform();
    static const std::set<std::string> supportPlatList = {"Ascend910B", "Ascend910_93", "Ascend950"};
    FUSION_PASS_CHECK(supportPlatList.count(currentPlatform_) == 0,
                      OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Fusion TransposeBatchMatMul not supported in platform: %s",
                                currentPlatform_.c_str()),
                      return false);
    return true;
}

bool TransposeBatchMatMulFusionPass::CheckPattern2Limit(const GNode& bmmNode)
{
    TensorDesc input0Desc;
    TensorDesc input1Desc;
    TensorDesc outputDesc;
    bmmNode.GetInputDesc(0, input0Desc);
    bmmNode.GetInputDesc(1, input1Desc);
    bmmNode.GetOutputDesc(0, outputDesc);

    // input need 4 dims
    FUSION_PASS_CHECK(input0Desc.GetShape().GetDimNum() != TRANSPOSE_BATCH_MATMUL_PATTERN2_INPUT_DIM ||
                      input1Desc.GetShape().GetDimNum() != TRANSPOSE_BATCH_MATMUL_PATTERN2_INPUT_DIM,
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Pattern2 need input 4 dims"),
                      return false);

    // input need satisfy A(B2,B1,1,K) B(1,B1,K,N)/(1,B1,N,K)
    std::vector<int64_t> x1Dims = input0Desc.GetShape().GetDims();
    std::vector<int64_t> x2Dims = input1Desc.GetShape().GetDims();
    FUSION_PASS_CHECK(x1Dims[2] != 1 || x2Dims[0] != 1 ||
                      x1Dims[1] != x2Dims[1] ||
                      (x1Dims[3] != x2Dims[2] && x1Dims[3] != x2Dims[3]),
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME,
                                "Shape must be A(B2,B1,1,K) B(1,B1,K,N)/(1,B1,N,K)"),
                      return false);

    // input need fp32
    DataType x1Dtype = input0Desc.GetDataType();
    DataType x2Dtype = input1Desc.GetDataType();
    DataType yDtype = outputDesc.GetDataType();
    FUSION_PASS_CHECK(x1Dtype != DT_FLOAT || x1Dtype != x2Dtype || x1Dtype != yDtype,
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Pattern2 need input fp32"),
                      return false);

    return true;
}

bool TransposeBatchMatMulFusionPass::CheckBmmTranspose(GNode* inNode0, GNode* inNode1)
{
    // Reject if x1 predecessor has perm [0,2,1] (not supported)
    FUSION_PASS_CHECK(CheckTransposeNode(*inNode0, TRANSPOSE_BATCH_MATMUL_PERM_021),
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "x1 trans with perm [0,2,1] not supported"),
                      return false);
    // Accept if x2 predecessor has perm [0,2,1] with single output consumer
    if (CheckTransposeNode(*inNode1, TRANSPOSE_BATCH_MATMUL_PERM_021)) {
        auto outNodesOfIn = inNode1->GetOutDataNodesAndPortIndexs(0);
        if (inNode1->GetOutDataNodesAndPortIndexs(0)!=nullptr && inNode1->GetOutDataNodesAndPortIndexs(0).size() == 1) {
            hasTransNode2_ = true;
            x2TransFlag_ = true;
            OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Found trans_node_2 with perm [0,2,1]");
            return true;
        }
    }
    // No x2 transpose found, continue without it
    return true;
}

bool TransposeBatchMatMulFusionPass::CheckTransposeNode(const GNode& transNode, 
                                                        const std::vector<int64_t>& expectedPerm)
{
    FUSION_PASS_CHECK(trans_node == nullptr,
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "node is null, not support fusion"),
                      return false);
    AscendString nodeType;
    transNode.GetType(nodeType);
    std::string typeStr = nodeType.GetString();
    if (typeStr != "Transpose" && typeStr != "TransposeD") {
        return false;
    }

    std::vector<int64_t> perm;
    transNode.GetAttr("perm", perm);
    //TODO 可能有950的特殊perm判断
    
    FUSION_PASS_CHECK(perm != expectedPerm,
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Perm not match: expected %s, got different",
                                (expectedPerm == TRANSPOSE_BATCH_MATMUL_PERM_102 ? "[1,0,2]" :
                                 expectedPerm == TRANSPOSE_BATCH_MATMUL_PERM_021 ? "[0,2,1]" : "[0,1,2]")),
                      return false);
    
    return true;
}


bool TransposeBatchMatMulFusionPass::CheckBatchMatMulNodePattern1(const GNode& bmmNode)
{
    // Check adj_x1/adj_x2 must be false
    bool adjX1 = false;
    bool adjX2 = false;
    bmmNode.GetAttr("adj_x1", adjX1);
    bmmNode.GetAttr("adj_x2", adjX2);
    FUSION_PASS_CHECK(adjX1 || adjX2,
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Only support no transpose"),
                      return false);

    TensorDesc input0Desc;
    TensorDesc input1Desc;
    TensorDesc outputDesc;
    bmmNode.GetInputDesc(0, input0Desc);
    bmmNode.GetInputDesc(1, input1Desc);
    bmmNode.GetOutputDesc(0, outputDesc);

    DataType x1Dtype = input0Desc.GetDataType();
    DataType x2Dtype = input1Desc.GetDataType();
    DataType yDtype = outputDesc.GetDataType();

    FUSION_PASS_CHECK(!(x1Dtype == DT_FLOAT || x1Dtype == DT_FLOAT16 || x1Dtype == DT_BF16),
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Only support fp32/fp16/bf16"),
                      return false);
    FUSION_PASS_CHECK(x1Dtype != x2Dtype || x1Dtype != yDtype,
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Input and output dtype must be same"),
                      return false);

    x1Shape_ = input0Desc.GetShape();
    x2Shape_ = input1Desc.GetShape();
    yShape_ = outputDesc.GetShape();

    FUSION_PASS_CHECK(x1Shape_.GetShapeSize() == -1 || x2Shape_.GetShapeSize() == -1 || yShape_.GetShapeSize() == -1,
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Only support static shape"),
                      return false);

    FUSION_PASS_CHECK(x1Shape_.GetDimNum() != TRANSPOSE_BATCH_MATMUL_PATTERN1_INPUT_DIM ||
                      x2Shape_.GetDimNum() != TRANSPOSE_BATCH_MATMUL_PATTERN1_INPUT_DIM,
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Pattern1 need input 3 dims"),
                      return false);

    std::vector<int64_t> x1Dims = x1Shape_.GetDims();
    std::vector<int64_t> x2Dims = x2Shape_.GetDims();
    batch_ = x2Dims[0];

    if (currentPlatform_ != "Ascend950") {
        int64_t inputK = x2Dims[1];
        int64_t inputN = x2Dims[2];
        bool supportKN = (inputK % 128 == 0) && (inputN % 128 == 0) && (batch_ < 65536);

        if (x1Dtype == DT_FLOAT && hasTransNode1_) {
            supportKN = true;
        }

        bool supportTransNode1 = supportKN && (batch_ * inputK < 65536) && (batch_ < 65536);
        bool notSupportTransNode1 = supportKN && (batch_ * inputK >= 65536) && (inputK < 65536);

        if (notSupportTransNode1) {
            hasTransNode1_ = false;
        }

        FUSION_PASS_CHECK(!(supportTransNode1 || notSupportTransNode1),
                          OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Shape not support: K=%ld, N=%ld, batch=%ld", inputK, inputN, batch_),
                          return false);
    } else {
        FUSION_PASS_CHECK(!hasTransNode1_ && !CheckOptimizedBatch(bmmNode),
                          OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "bmm node's shape not support fusion for Ascend950"),
                          return false);
    }

    return true;
}

bool TransposeBatchMatMulFusionPass::MeetRequirementsPattern1(const std::unique_ptr<MatchResult>& matchResult, GNode& bmmNode)
{
    // Step 1: Get input0 predecessor, check if valid Transpose with perm [1,0,2]
    hasTransNode1_ = false;
    auto [inNode0, port0] = bmmNode.GetInDataNodesAndPortIndexs(0);
    if (CheckTransposeNode(*inNode0, TRANSPOSE_BATCH_MATMUL_PERM_102)) {
        hasTransNode1_ = true;
        OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Found trans_node_1 with perm [1,0,2]");
    }

    // Step 2: Get input1 predecessor, handle transNode2 based on platform
    hasTransNode2_ = false;
    x2TransFlag_ = false;
    auto [inNode1, port1] = bmmNode.GetInDataNodesAndPortIndexs(1);
    if (currentPlatform_ == "Ascend950") {
        FUSION_PASS_CHECK(!CheckBmmTranspose(inNode0, inNode1),
                          OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "bmm node's attr not support trans"),
                          return false);
    }

    // Step 3: Get output0 successor, check if valid Transpose with perm [1,0,2]
    auto outNodes = bmmNode.GetOutDataNodesAndPortIndexs(0);
    FUSION_PASS_CHECK(outNodes.empty(),
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "BatchMatMul has no output node"),
                      return false);
    auto [outNode, outPort] = outNodes[0];
    FUSION_PASS_CHECK(!CheckTransposeNode(*outNode, TRANSPOSE_BATCH_MATMUL_PERM_102),
                      OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Output Transpose perm must be [1,0,2]"),
                      return false);
    transNode3_ = *outNode;
    OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Found trans_node_3 with perm [1,0,2]");

    // Step 4: Check transNode1 has only one output consumer
    if (hasTransNode1_ && inNode0 != nullptr) {
        auto outNodesOfIn = inNode->GetOutDataNodesAndPortIndexs(0);
        if (outNodesOfIn.size() > 1) {
            hasTransNode1_ = false;
            OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "trans_node_1 has multiple output consumers, ignoring");
        }
    }

    // Step 5: Check BatchMatMul node conditions
    if (!CheckBatchMatMulNodePattern1(bmmNode)) {
        return false;
    }

    batchSplitFactor_ = 1;
    GetBatchSplitFactor(bmmNode, transNode3_);

    return true;
}

std::vector<PatternUniqPtr> TransposeBatchMatMulFusionPass::Patterns()
{
    OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Enter Patterns for TransposeBatchMatMulFusionPass");
    std::vector<PatternUniqPtr> patternGraphs;

    const std::vector<std::string> bmmOpTypes = {TRANSPOSE_BATCH_MATMUL_OP_TYPE, TRANSPOSE_BATCH_MATMUL_OP_TYPE_V2};

    for (size_t i = 0; i < bmmOpTypes.size(); ++i) {
        std::string patternName = TRANSPOSE_BATCH_MATMUL_PASS_NAME + "_pattern" + std::to_string(i + 1);
        auto graphBuilder = es::EsGraphBuilder(patternName.c_str());
        auto x1 = graphBuilder.CreateInput(0);
        auto x2 = graphBuilder.CreateInput(1);
        es::EsTensorHolder bmmOutput;
        if (bmmOpTypes[i] == TRANSPOSE_BATCH_MATMUL_OP_TYPE) {
            bmmOutput = es::BatchMatMul(x1, x2);
        } else {
            bmmOutput = es::BatchMatMulV2(x1, x2);
        }
        auto graph = graphBuilder.BuildAndReset({bmmOutput});
        auto pattern = std::make_unique<Pattern>(std::move(*graph));
        pattern->CaptureTensor({*bmmOutput.GetProducer(), 0});
        patternGraphs.emplace_back(std::move(pattern));
    }

    return patternGraphs;
}


bool TransposeBatchMatMulFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Enter MeetRequirements for TransposeBatchMatMulFusionPass");

    if (!IsTargetPlatform()) {
        return false;
    }

    NodeIo bmmNodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(TRANSPOSE_BATCH_MATMUL_CAPTURE_TENSOR_INDEX, bmmNodeIo) != SUCCESS,
                      OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Failed to GetCapture tensor"),
                      return false);

    GNode bmmNode = bmmNodeIo.node;
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc yDesc;
    FUSION_PASS_CHECK(bmmNode.GetInputDesc(0, x1Desc) != SUCCESS,
                      OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Failed to GetInputDesc for x1."),
                      return false);
    FUSION_PASS_CHECK(bmmNode.GetInputDesc(1, x2Desc) != SUCCESS,
                      OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Failed to GetInputDesc for x2."),
                      return false);
    FUSION_PASS_CHECK(bmmNode.GetOutputDesc(0, yDesc) != SUCCESS,
                      OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Failed to GetInputDesc for y."),
                      return false);
    if (!CheckPattern2Limit(bmmNode)) {
        return MeetRequirementsPattern1(matchResult, bmmNode);
    } else {
        // TODO: Implement MeetRequirementsPattern2
        return false;
    }
}


// bool TransposeBatchMatMulFusionPass::MeetRequirementsPattern2(const std::unique_ptr<MatchResult>& matchResult)
// {
//     NodeIo bmmNodeIo;
//     if (matchResult->GetCapturedTensor(TRANSPOSE_BATCH_MATMUL_CAPTURE_TENSOR_INDEX, bmmNodeIo) != SUCCESS) {
//         return false;
//     }
//     GNode bmmNode = bmmNodeIo.node;

//     AscendString nodeType;
//     bmmNode.GetType(nodeType);
//     std::string typeStr = nodeType.GetString();
//     if (typeStr != TRANSPOSE_BATCH_MATMUL_OP_TYPE && typeStr != TRANSPOSE_BATCH_MATMUL_OP_TYPE_V2) {
//         OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Node type must be BatchMatMul/BatchMatMulV2");
//         return false;
//     }

//     bool adjX1 = false;
//     bmmNode.GetAttr("adj_x1", adjX1);
//     if (adjX1) {
//         OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Pattern2 not support x1 trans");
//         return false;
//     }

//     TensorDesc input0Desc;
//     bmmNode.GetInputDesc(0, input0Desc);
//     TensorDesc input1Desc;
//     bmmNode.GetInputDesc(1, input1Desc);
//     TensorDesc outputDesc;
//     bmmNode.GetOutputDesc(0, outputDesc);

//     DataType x1Dtype = input0Desc.GetDataType();
//     DataType x2Dtype = input1Desc.GetDataType();
//     DataType yDtype = outputDesc.GetDataType();

//     if (x1Dtype != DT_FLOAT || x1Dtype != x2Dtype || x1Dtype != yDtype) {
//         OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Pattern2 only support fp32");
//         return false;
//     }

//     std::vector<int64_t> x1Dims = x1Shape_.GetDims();
//     std::vector<int64_t> x2Dims = x2Shape_.GetDims();

//     if (x1Dims[2] != 1 || x2Dims[0] != 1 ||
//         x1Dims[1] != x2Dims[1] ||
//         (x1Dims[3] != x2Dims[2] && x1Dims[3] != x2Dims[3])) {
//         OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Shape must be A(B2,B1,1,K) B(1,B1,K,N)/(1,B1,N,K)");
//         return false;
//     }

//     bool supportInnerAxis = (currentPlatform_ == "Ascend950") || 
//                             (x1Dims[1] * x1Dims[3] < 65536);
//     if (!supportInnerAxis) {
//         OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Inner axis must < 65536");
//         return false;
//     }

//     if (currentPlatform_ == "Ascend950" && typeStr == TRANSPOSE_BATCH_MATMUL_OP_TYPE_V2) {
//         if (bmmNode.GetInputsSize() > TRANSPOSE_BATCH_MATMUL_INPUT_SIZE_WITHOUT_BIAS) {
//             OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "TransposeBatchMatMul not support bias");
//             return false;
//         }
//     }

//     batchSplitFactor_ = 1;
//     return true;
// }

bool TransposeBatchMatMulFusionPass::CheckOptimizedBatch(const GNode& bmmNode)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
            platformInfo, optionalInfo) != SUCCESS) {
        return false;
    }

    TensorDesc input0Desc;
    bmmNode.GetInputDesc(0, input0Desc);
    TensorDesc input1Desc;
    bmmNode.GetInputDesc(1, input1Desc);

    std::vector<int64_t> x1Dims = input0Desc.GetShape().GetDims();
    std::vector<int64_t> x2Dims = input1Desc.GetShape().GetDims();

    DataType dtype = input0Desc.GetDataType();
    uint64_t dtypeSize = (dtype == DT_FLOAT) ? TRANSPOSE_BATCH_MATMUL_FLOAT32_SIZE : TRANSPOSE_BATCH_MATMUL_FLOAT16_SIZE;

    return CheckShapeEqualToMul(platformInfo, dtypeSize, x1Dims, x2Dims) ||
           CheckIterBatchMatmul(platformInfo, dtypeSize, x1Dims, x2Dims);
}

bool TransposeBatchMatMulFusionPass::CheckShapeEqualToMul(const fe::PlatformInfo& platformInfo, 
                                                          uint64_t dtypeSize,
                                                          const std::vector<int64_t>& inputShapeX1,
                                                          const std::vector<int64_t>& inputShapeX2)
{
    uint64_t inputM = inputShapeX1[1];
    uint64_t inputK = inputShapeX1[TRANSPOSE_BATCH_MATMUL_DIM_TWO];
    uint64_t inputN = inputShapeX2[TRANSPOSE_BATCH_MATMUL_DIM_TWO];
    uint64_t batchNum = inputShapeX1[0];

    if (batchNum < TRANSPOSE_BATCH_MATMUL_MIN_BATCH_SIZE) return false;
    if (inputK != 1) return false;
    if (inputN > TRANSPOSE_BATCH_MATMUL_BLOCK_BYTE_SIZE / dtypeSize && inputN <= TRANSPOSE_BATCH_MATMUL_BLOCK_SIZE_256 / dtypeSize) return false;
    if (inputN == 1) return false;

    uint64_t alignNum = TRANSPOSE_BATCH_MATMUL_BLOCK_BYTE_SIZE / dtypeSize;
    uint64_t alignM = (inputM + alignNum - 1) / alignNum;
    uint64_t alignN = (inputN + alignNum - 1) / alignNum;

    if ((alignM + alignN + alignM * alignN) * dtypeSize > platformInfo.ai_core_spec.ub_size) {
        return false;
    }

    return inputN % (TRANSPOSE_BATCH_MATMUL_BLOCK_SIZE_256 / dtypeSize) != 0;
}

bool TransposeBatchMatMulFusionPass::CheckIterBatchMatmul(const fe::PlatformInfo& platformInfo,
                                                          uint64_t dtypeSize,
                                                          const std::vector<int64_t>& inputShapeX1,
                                                          const std::vector<int64_t>& inputShapeX2)
{
    uint64_t inputM = inputShapeX1[1];
    uint64_t inputK = inputShapeX1[TRANSPOSE_BATCH_MATMUL_DIM_TWO];
    uint64_t inputN = inputShapeX2[TRANSPOSE_BATCH_MATMUL_DIM_TWO];
    uint64_t batchNum = inputShapeX1[0];
    uint64_t aicNum = platformInfo.soc_info.ai_core_cnt;

    uint64_t alignM = (inputM + TRANSPOSE_BATCH_MATMUL_BASIC_BLOCK_SIZE_16 - 1) / TRANSPOSE_BATCH_MATMUL_BASIC_BLOCK_SIZE_16;
    uint64_t alignK = (inputK + TRANSPOSE_BATCH_MATMUL_BASIC_BLOCK_SIZE_16 - 1) / TRANSPOSE_BATCH_MATMUL_BASIC_BLOCK_SIZE_16;
    uint64_t alignN = (inputN + TRANSPOSE_BATCH_MATMUL_BASIC_BLOCK_SIZE_16 - 1) / TRANSPOSE_BATCH_MATMUL_BASIC_BLOCK_SIZE_16;

    uint64_t inputSizeOneBatch = (alignM * alignK + alignK * alignN) * dtypeSize;
    uint64_t iterBatch = platformInfo.ai_core_spec.l1_size / inputSizeOneBatch;

    if (iterBatch <= 1) return false;

    uint64_t preCoreBatch = (batchNum + aicNum - 1) / aicNum;
    iterBatch = std::max(std::min(iterBatch, preCoreBatch), 1UL);

    uint64_t iterBatchL0A = platformInfo.ai_core_spec.l0_a_size / TRANSPOSE_BATCH_MATMUL_DOUBLE_SIZE / (alignM * alignK * dtypeSize);
    uint64_t iterBatchL0B = platformInfo.ai_core_spec.l0_b_size / TRANSPOSE_BATCH_MATMUL_DOUBLE_SIZE / (alignK * alignN * dtypeSize);
    uint64_t iterBatchL0C = platformInfo.ai_core_spec.l0_c_size / TRANSPOSE_BATCH_MATMUL_DOUBLE_SIZE / (alignM * alignN * TRANSPOSE_BATCH_MATMUL_FLOAT32_SIZE);
    uint64_t iterBatchL1 = platformInfo.ai_core_spec.l1_size / TRANSPOSE_BATCH_MATMUL_DOUBLE_SIZE / ((alignM * alignK + alignK * alignN) * dtypeSize);

    constexpr double TRANSPOSE_BATCH_MATMUL_DEFAULT_BALANCE_OF_BATCH = 0.8;
    if (std::min({iterBatchL0A, iterBatchL0B, iterBatchL0C}) < 1UL) {
        double avgIterBatch = static_cast<double>(batchNum) / static_cast<double>(aicNum);
        double actualMaxIterBatch = static_cast<double>(
            (((batchNum + iterBatchL1 - 1) / iterBatchL1) + aicNum - 1) / aicNum * iterBatchL1);
        double balanceRateOfBatch = avgIterBatch / actualMaxIterBatch;
        if (balanceRateOfBatch < TRANSPOSE_BATCH_MATMUL_DEFAULT_BALANCE_OF_BATCH) {
            return false;
        }
    }

    return true;
}

bool TransposeBatchMatMulFusionPass::CheckReshapeNode(const GNode& reshapeNode)
{
    AscendString nodeType;
    reshapeNode.GetType(nodeType);
    std::string typeStr = nodeType.GetString();
    if (typeStr != "Reshape") {
        return false;
    }
    
    auto outNodes = reshapeNode.GetOutDataNodesAndPortIndexs(0);
    if (outNodes.size() > 1) {
        return false;
    }
    
    TensorDesc inDesc;
    reshapeNode.GetInputDesc(0, inDesc);
    TensorDesc outDesc;
    reshapeNode.GetOutputDesc(0, outDesc);
    
    if (inDesc.GetShape().GetDimNum() != TRANSPOSE_BATCH_MATMUL_PATTERN1_INPUT_DIM || 
        outDesc.GetShape().GetDimNum() != TRANSPOSE_BATCH_MATMUL_PATTERN1_INPUT_DIM) {
        return false;
    }
    
    return true;
}

void TransposeBatchMatMulFusionPass::GetBatchSplitFactor(const GNode& bmmNode, const GNode& transNode3)
{
    auto outNodes = transNode3.GetOutDataNodesAndPortIndexs(0);
    if (outNodes.empty()) {
        batchSplitFactor_ = 1;
        return;
    }
    
    auto [reshape1, port1] = outNodes[0];
    if (reshape1 == nullptr) {
        batchSplitFactor_ = 1;
        return;
    }
    
    AscendString type1;
    reshape1->GetType(type1);
    if (type1.GetString() != "Reshape") {
        batchSplitFactor_ = 1;
        return;
    }
    
    if (!CheckReshapeNode(*reshape1)) {
        batchSplitFactor_ = 1;
        return;
    }
    
    auto outNodes2 = reshape1->GetOutDataNodesAndPortIndexs(0);
    if (outNodes2.empty()) {
        batchSplitFactor_ = 1;
        return;
    }
    
    auto [reshape2, port2] = outNodes2[0];
    if (reshape2 == nullptr || !CheckReshapeNode(*reshape2)) {
        batchSplitFactor_ = 1;
        return;
    }
    
    auto outNodes3 = reshape2->GetOutDataNodesAndPortIndexs(0);
    if (outNodes3.empty()) {
        batchSplitFactor_ = 1;
        return;
    }
    
    auto [trans4, port4] = outNodes3[0];
    if (trans4 == nullptr) {
        batchSplitFactor_ = 1;
        return;
    }
    
    AscendString type4;
    trans4->GetType(type4);
    if (type4.GetString() != "Transpose" && type4.GetString() != "TransposeD") {
        batchSplitFactor_ = 1;
        return;
    }
    
    if (!CheckTransposeNode(*trans4, TRANSPOSE_BATCH_MATMUL_PERM_102)) {
        batchSplitFactor_ = 1;
        return;
    }
    
    TensorDesc outDesc3;
    transNode3.GetOutputDesc(0, outDesc3);
    TensorDesc outDesc4;
    trans4->GetOutputDesc(0, outDesc4);
    
    std::vector<int64_t> outShape3 = outDesc3.GetShape().GetDims();
    std::vector<int64_t> outShape4 = outDesc4.GetShape().GetDims();
    
    if (outShape3.size() != TRANSPOSE_BATCH_MATMUL_PATTERN1_INPUT_DIM || outShape4.size() != TRANSPOSE_BATCH_MATMUL_PATTERN1_INPUT_DIM) {
        batchSplitFactor_ = 1;
        return;
    }
    
    if (batch_ % outShape4[0] != 0 || outShape3[0] != outShape4[1]) {
        batchSplitFactor_ = 1;
        return;
    }
    
    batchSplitFactor_ = outShape4[0];
    OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "batch_split_factor = %ld", batchSplitFactor_);
}

std::unique_ptr<Graph> TransposeBatchMatMulFusionPass::Replacement(
    const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Enter Replacement for TransposeBatchMatMulFusionPass");

    int32_t x1DimNum = static_cast<int32_t>(x1Shape_.GetDimNum());
    
    if (x1DimNum == TRANSPOSE_BATCH_MATMUL_PATTERN1_INPUT_DIM) {
        return BuildPattern1Replacement(matchResult);
    } else if (x1DimNum == TRANSPOSE_BATCH_MATMUL_PATTERN2_INPUT_DIM) {
        return BuildPattern2Replacement(matchResult);
    }

    OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Replacement failed: unexpected input dim");
    return nullptr;
}

GraphUniqPtr TransposeBatchMatMulFusionPass::BuildPattern1Replacement(
    const std::unique_ptr<MatchResult>& matchResult)
{
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    
    for (const auto& subgraphInput : subgraphInputs) {
        auto allInputs = subgraphInput.GetAllInputs();
        for (const auto& matchNode : allInputs) {
            TensorDesc tensorDesc;
            matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
            inputShapes.emplace_back(tensorDesc.GetShape());
            inputDtypes.emplace_back(tensorDesc.GetDataType());
            inputFormats.emplace_back(tensorDesc.GetFormat());
        }
    }

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement_pattern1");
    auto rX1 = replaceGraphBuilder.CreateInput(0, "x1", inputDtypes[0], inputFormats[0], 
                                               inputShapes[0].GetDims());
    auto rX2 = replaceGraphBuilder.CreateInput(1, "x2", inputDtypes[1], inputFormats[1],
                                               inputShapes[1].GetDims());

    TbmmPerms perms;
    perms.permX1 = hasTransNode1_ ? TRANSPOSE_BATCH_MATMUL_PERM_102 : TRANSPOSE_BATCH_MATMUL_PERM_012;
    perms.permX2 = hasTransNode2_ ? TRANSPOSE_BATCH_MATMUL_PERM_021 : TRANSPOSE_BATCH_MATMUL_PERM_012;
    perms.permY = TRANSPOSE_BATCH_MATMUL_PERM_102;

    auto tbmmOutput = es::TransposeBatchMatMul(rX1, rX2, nullptr, nullptr,
                                               perms.permX1, perms.permX2, perms.permY,
                                               false, batchSplitFactor_);

    std::vector<es::EsTensorHolder> outputs = {tbmmOutput};
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset(outputs);

    std::vector<Shape> inferInputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto allInputs = subgraphInput.GetAllInputs();
        for (const auto& matchNode : allInputs) {
            TensorDesc tensorDesc;
            matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
            inferInputShapes.emplace_back(tensorDesc.GetShape());
        }
    }

    FUSION_PASS_CHECK(GeUtils::InferShape(*replaceGraph, inferInputShapes) != SUCCESS,
                      OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "InferShape failed for pattern1 replacement"),
                      return nullptr);

    OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Pattern1 replacement success");
    return replaceGraph;
}

GraphUniqPtr TransposeBatchMatMulFusionPass::BuildPattern2Replacement(
    const std::unique_ptr<MatchResult>& matchResult)
{
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    
    for (const auto& subgraphInput : subgraphInputs) {
        auto allInputs = subgraphInput.GetAllInputs();
        for (const auto& matchNode : allInputs) {
            TensorDesc tensorDesc;
            matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
            inputShapes.emplace_back(tensorDesc.GetShape());
            inputDtypes.emplace_back(tensorDesc.GetDataType());
            inputFormats.emplace_back(tensorDesc.GetFormat());
        }
    }

    std::vector<int64_t> x1Dims = inputShapes[0].GetDims();
    std::vector<int64_t> x2Dims = inputShapes[1].GetDims();
    std::vector<int64_t> yDims = inputShapes[0].GetDims();

    tbmmShapeX1_ = {x1Dims[0], x1Dims[1], x1Dims[3]};
    tbmmShapeX2_ = {x2Dims[1], x2Dims[2], x2Dims[3]};
    tbmmShapeY_ = {yDims[0], yDims[1], yDims[3]};

    OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Pattern2: tbmmShapeX1=%ld,%ld,%ld tbmmShapeX2=%ld,%ld,%ld tbmmShapeY=%ld,%ld,%ld",
              tbmmShapeX1_[0], tbmmShapeX1_[1], tbmmShapeX1_[2],
              tbmmShapeX2_[0], tbmmShapeX2_[1], tbmmShapeX2_[2],
              tbmmShapeY_[0], tbmmShapeY_[1], tbmmShapeY_[2]);

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement_pattern2");
    auto rX1 = replaceGraphBuilder.CreateInput(0, "x1", inputDtypes[0], inputFormats[0], tbmmShapeX1_);
    auto rX2 = replaceGraphBuilder.CreateInput(1, "x2", inputDtypes[1], inputFormats[1], tbmmShapeX2_);

    TbmmPerms perms;
    perms.permX1 = TRANSPOSE_BATCH_MATMUL_PERM_102;
    perms.permX2 = x2TransFlag_ ? TRANSPOSE_BATCH_MATMUL_PERM_021 : TRANSPOSE_BATCH_MATMUL_PERM_012;
    perms.permY = TRANSPOSE_BATCH_MATMUL_PERM_102;

    auto tbmmOutput = es::TransposeBatchMatMul(rX1, rX2, nullptr, nullptr,
                                               perms.permX1, perms.permX2, perms.permY,
                                               false, 1);

    std::vector<es::EsTensorHolder> outputs = {tbmmOutput};
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset(outputs);

    std::vector<Shape> inferInputShapes;
    Shape tbmmX1Shape(tbmmShapeX1_);
    Shape tbmmX2Shape(tbmmShapeX2_);
    inferInputShapes.emplace_back(tbmmX1Shape);
    inferInputShapes.emplace_back(tbmmX2Shape);

    FUSION_PASS_CHECK(GeUtils::InferShape(*replaceGraph, inferInputShapes) != SUCCESS,
                      OPS_LOG_E(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "InferShape failed for pattern2 replacement"),
                      return nullptr);

    OPS_LOG_I(TRANSPOSE_BATCH_MATMUL_PASS_NAME, "Pattern2 replacement success");
    return replaceGraph;
}

REG_FUSION_PASS(TransposeBatchMatMulFusionPass).Stage(CustomPassStage::kAfterInferShape);
}  // namespace ops