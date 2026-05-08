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
const std::string kPassName = "TransposeBatchMatMulFusionPass";
const std::string kBatchMatMul = "BatchMatMul";
const std::string kBatchMatMulV2 = "BatchMatMulV2";
const int32_t kCaptureBmmIdx = 0;
const uint64_t kBlockByteSize = 32;
const uint64_t kBasicBlockSize16 = 16;
const uint64_t kBlockSize256 = 256;
const uint64_t kFloat32Size = 4;
const uint64_t kFloat16Size = 2;
const uint64_t kDoubleSize = 2;
const uint64_t kDimTwo = 2;
const int32_t kInputSizeWithoutBias = 2;
const uint64_t kMinBatchSize = 128;
}

const std::vector<int64_t> TransposeBatchMatMulFusionPass::kPerm012 = {0, 1, 2};
const std::vector<int64_t> TransposeBatchMatMulFusionPass::kPerm102 = {1, 0, 2};
const std::vector<int64_t> TransposeBatchMatMulFusionPass::kPerm021 = {0, 2, 1};

std::string TransposeBatchMatMulFusionPass::GetPlatform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(
            platformInfo, optionalInfo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Get platform_info failed.");
        return "";
    }
    return platformInfo.str_info.short_soc_version;
}

bool TransposeBatchMatMulFusionPass::IsTargetPlatform()
{
    currentPlatform_ = GetPlatform();
    static const std::set<std::string> supportPlatList = {"Ascend910B", "Ascend910_93", "Ascend950"};
    if (supportPlatList.count(currentPlatform_) == 0) {
        OPS_LOG_D(kPassName.c_str(), "Fusion TransposeBatchMatMul not supported in platform: %s", 
                  currentPlatform_.c_str());
        return false;
    }
    return true;
}

std::vector<PatternUniqPtr> TransposeBatchMatMulFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for TransposeBatchMatMulFusionPass");
    std::vector<PatternUniqPtr> patternGraphs;

    std::string patternName1 = kPassName + "_pattern1";
    auto graphBuilder = es::EsGraphBuilder(patternName1.c_str());
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);
    auto bmmOutput = es::BatchMatMul(x1, x2);
    auto graph = graphBuilder.BuildAndReset({bmmOutput});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*bmmOutput.GetProducer(), 0});
    patternGraphs.emplace_back(std::move(pattern));

    auto x1v2 = graphBuilder.CreateInput(0);
    auto x2v2 = graphBuilder.CreateInput(1);
    auto bmmOutputv2 = es::BatchMatMulV2(x1v2, x2v2);
    auto graphv2 = graphBuilder.BuildAndReset({bmmOutputv2});
    auto patternv2 = std::make_unique<Pattern>(std::move(*graphv2));
    patternv2->CaptureTensor({*bmmOutputv2.GetProducer(), 0});
    patternGraphs.emplace_back(std::move(patternv2));

    // std::string patternName2 = kPassName + "_pattern2";
    // auto graphBuilder2 = es::EsGraphBuilder(patternName2.c_str());
    // auto x1p2 = graphBuilder2.CreateInput(0);
    // auto x2p2 = graphBuilder2.CreateInput(1);
    // auto bmmOutput2 = es::BatchMatMulV3(x1p2, x2p2);
    // std::vector<es::EsTensorHolder> outputs2;
    // outputs2.push_back(bmmOutput2);
    // auto graph2 = graphBuilder2.BuildAndReset(outputs2);
    // auto pattern2 = std::make_unique<Pattern>(std::move(*graph2));
    // pattern2->CaptureTensor({*bmmOutput2.GetProducer(), 0});
    // patternGraphs.emplace_back(std::move(pattern2));

    return patternGraphs;
}

bool TransposeBatchMatMulFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for TransposeBatchMatMulFusionPass");

    if (!IsTargetPlatform()) {
        return false;
    }

    NodeIo bmmNodeIo;
    if (matchResult->GetCapturedTensor(kCaptureBmmIdx, bmmNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to GetCapture tensor");
        return false;
    }

    GNode bmmNode = bmmNodeIo.node;
    AscendString nodeName;
    bmmNode.GetName(nodeName);
    nodeName_ = nodeName.GetString();

    TensorDesc input0Desc;
    bmmNode.GetInputDesc(0, input0Desc);
    TensorDesc input1Desc;
    bmmNode.GetInputDesc(1, input1Desc);
    TensorDesc outputDesc;
    bmmNode.GetOutputDesc(0, outputDesc);

    x1Shape_ = input0Desc.GetShape();
    x2Shape_ = input1Desc.GetShape();
    yShape_ = outputDesc.GetShape();

    if (x1Shape_.GetShapeSize() == -1 || x2Shape_.GetShapeSize() == -1 || yShape_.GetShapeSize() == -1) {
        OPS_LOG_D(kPassName.c_str(), "Only support static shape");
        return false;
    }

    int32_t x1DimNum = static_cast<int32_t>(x1Shape_.GetDimNum());
    int32_t x2DimNum = static_cast<int32_t>(x2Shape_.GetDimNum());

    OPS_LOG_D(kPassName.c_str(), "x1Dim=%d, x2Dim=%d", x1DimNum, x2DimNum);

    if (x1DimNum == kPattern1InputDim && x2DimNum == kPattern1InputDim) {
        return CheckPattern1Condition(matchResult);
    } else if (x1DimNum == kPattern2InputDim && x2DimNum == kPattern2InputDim) {
        return CheckPattern2Condition(matchResult);
    }

    OPS_LOG_D(kPassName.c_str(), "Input dim not support");
    return false;
}

bool TransposeBatchMatMulFusionPass::CheckPattern1Condition(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo bmmNodeIo;
    if (matchResult->GetCapturedTensor(kCaptureBmmIdx, bmmNodeIo) != SUCCESS) {
        return false;
    }
    GNode bmmNode = bmmNodeIo.node;

    AscendString nodeType;
    bmmNode.GetType(nodeType);
    std::string typeStr = nodeType.GetString();
    if (typeStr != kBatchMatMul && typeStr != kBatchMatMulV2) {
        OPS_LOG_D(kPassName.c_str(), "Node type must be BatchMatMul/BatchMatMulV2");
        return false;
    }

    bool adjX1 = false;
    bool adjX2 = false;
    bmmNode.GetAttr("adj_x1", adjX1);
    bmmNode.GetAttr("adj_x2", adjX2);
    if (adjX1 || adjX2) {
        OPS_LOG_D(kPassName.c_str(), "Only support no transpose");
        return false;
    }

    TensorDesc input0Desc;
    bmmNode.GetInputDesc(0, input0Desc);
    TensorDesc input1Desc;
    bmmNode.GetInputDesc(1, input1Desc);
    TensorDesc outputDesc;
    bmmNode.GetOutputDesc(0, outputDesc);

    DataType x1Dtype = input0Desc.GetDataType();
    DataType x2Dtype = input1Desc.GetDataType();
    DataType yDtype = outputDesc.GetDataType();

    if (!(x1Dtype == DT_FLOAT || x1Dtype == DT_FLOAT16 || x1Dtype == DT_BF16)) {
        OPS_LOG_D(kPassName.c_str(), "Only support fp32/fp16/bf16");
        return false;
    }
    if (x1Dtype != x2Dtype || x1Dtype != yDtype) {
        OPS_LOG_D(kPassName.c_str(), "Input and output dtype must be same");
        return false;
    }

    std::vector<int64_t> x1Dims = x1Shape_.GetDims();
    std::vector<int64_t> x2Dims = x2Shape_.GetDims();
    batch_ = x2Dims[0];

    hasTransNode1_ = false;
    hasTransNode2_ = false;

    auto [inNode0, port0] = bmmNode.GetInDataNodesAndPortIndexs(0);
    if (inNode0 != nullptr) {
        AscendString inNodeType;
        inNode0->GetType(inNodeType);
        std::string inType = inNodeType.GetString();
        if (inType == "Transpose" || inType == "TransposeD") {
            if (CheckTransposeNode(*inNode0, kPerm102)) {
                transNode1_ = *inNode0;
                hasTransNode1_ = true;
                OPS_LOG_D(kPassName.c_str(), "Found trans_node_1 with perm [1,0,2]");
            }
        }
    }

    auto [inNode1, port1] = bmmNode.GetInDataNodesAndPortIndexs(1);
    if (inNode1 != nullptr && currentPlatform_ == "Ascend950") {
        AscendString inNodeType;
        inNode1->GetType(inNodeType);
        std::string inType = inNodeType.GetString();
        if (inType == "Transpose" || inType == "TransposeD") {
            if (CheckTransposeNode(*inNode1, kPerm021)) {
                transNode2_ = *inNode1;
                hasTransNode2_ = true;
                x2TransFlag_ = true;
                OPS_LOG_D(kPassName.c_str(), "Found trans_node_2 with perm [0,2,1]");
            }
        }
    }

    auto outNodes = bmmNode.GetOutDataNodesAndPortIndexs(0);
    if (outNodes.empty()) {
        OPS_LOG_D(kPassName.c_str(), "BatchMatMul has no output node");
        return false;
    }
    
    auto [outNode, outPort] = outNodes[0];
    if (outNode == nullptr) {
        OPS_LOG_D(kPassName.c_str(), "Output node is null");
        return false;
    }
    
    AscendString outNodeType;
    outNode->GetType(outNodeType);
    std::string outType = outNodeType.GetString();
    if (outType != "Transpose" && outType != "TransposeD") {
        OPS_LOG_D(kPassName.c_str(), "Output node must be Transpose/TransposeD");
        return false;
    }
    
    if (!CheckTransposeNode(*outNode, kPerm102)) {
        OPS_LOG_D(kPassName.c_str(), "Output Transpose perm must be [1,0,2]");
        return false;
    }
    
    transNode3_ = *outNode;
    OPS_LOG_D(kPassName.c_str(), "Found trans_node_3 with perm [1,0,2]");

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
        
        if (!(supportTransNode1 || notSupportTransNode1)) {
            OPS_LOG_D(kPassName.c_str(), "Shape not support: K=%ld, N=%ld, batch=%ld", inputK, inputN, batch_);
            return false;
        }
    } else {
        if (!hasTransNode1_ && !CheckOptimizedBatch(bmmNode)) {
            OPS_LOG_D(kPassName.c_str(), "bmm node's shape not support fusion for Ascend950");
            return false;
        }
    }

    batchSplitFactor_ = 1;
    GetBatchSplitFactor(bmmNode, transNode3_);

    return true;
}

bool TransposeBatchMatMulFusionPass::CheckPattern2Condition(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo bmmNodeIo;
    if (matchResult->GetCapturedTensor(kCaptureBmmIdx, bmmNodeIo) != SUCCESS) {
        return false;
    }
    GNode bmmNode = bmmNodeIo.node;

    AscendString nodeType;
    bmmNode.GetType(nodeType);
    std::string typeStr = nodeType.GetString();
    if (typeStr != kBatchMatMul && typeStr != kBatchMatMulV2) {
        OPS_LOG_D(kPassName.c_str(), "Node type must be BatchMatMul/BatchMatMulV2");
        return false;
    }

    bool adjX1 = false;
    bmmNode.GetAttr("adj_x1", adjX1);
    if (adjX1) {
        OPS_LOG_D(kPassName.c_str(), "Pattern2 not support x1 trans");
        return false;
    }

    TensorDesc input0Desc;
    bmmNode.GetInputDesc(0, input0Desc);
    TensorDesc input1Desc;
    bmmNode.GetInputDesc(1, input1Desc);
    TensorDesc outputDesc;
    bmmNode.GetOutputDesc(0, outputDesc);

    DataType x1Dtype = input0Desc.GetDataType();
    DataType x2Dtype = input1Desc.GetDataType();
    DataType yDtype = outputDesc.GetDataType();

    if (x1Dtype != DT_FLOAT || x1Dtype != x2Dtype || x1Dtype != yDtype) {
        OPS_LOG_D(kPassName.c_str(), "Pattern2 only support fp32");
        return false;
    }

    std::vector<int64_t> x1Dims = x1Shape_.GetDims();
    std::vector<int64_t> x2Dims = x2Shape_.GetDims();

    if (x1Dims[2] != 1 || x2Dims[0] != 1 ||
        x1Dims[1] != x2Dims[1] ||
        (x1Dims[3] != x2Dims[2] && x1Dims[3] != x2Dims[3])) {
        OPS_LOG_D(kPassName.c_str(), "Shape must be A(B2,B1,1,K) B(1,B1,K,N)/(1,B1,N,K)");
        return false;
    }

    bool supportInnerAxis = (currentPlatform_ == "Ascend950") || 
                            (x1Dims[1] * x1Dims[3] < 65536);
    if (!supportInnerAxis) {
        OPS_LOG_D(kPassName.c_str(), "Inner axis must < 65536");
        return false;
    }

    if (currentPlatform_ == "Ascend950" && typeStr == kBatchMatMulV2) {
        if (bmmNode.GetInputsSize() > kInputSizeWithoutBias) {
            OPS_LOG_D(kPassName.c_str(), "TransposeBatchMatMul not support bias");
            return false;
        }
    }

    batchSplitFactor_ = 1;
    return true;
}

bool TransposeBatchMatMulFusionPass::CheckTransposeNode(const GNode& transNode, 
                                                        const std::vector<int64_t>& expectedPerm)
{
    AscendString nodeType;
    transNode.GetType(nodeType);
    std::string typeStr = nodeType.GetString();
    if (typeStr != "Transpose" && typeStr != "TransposeD") {
        return false;
    }

    if (currentPlatform_ == "Ascend950") {
        return CheckTransposeNodeFor950(transNode, expectedPerm);
    }

    std::vector<int64_t> perm;
    transNode.GetAttr("perm", perm);
    
    if (perm != expectedPerm) {
        OPS_LOG_D(kPassName.c_str(), "Perm not match: expected %s, got different", 
                  (expectedPerm == kPerm102 ? "[1,0,2]" : 
                   expectedPerm == kPerm021 ? "[0,2,1]" : "[0,1,2]"));
        return false;
    }
    
    return true;
}

bool TransposeBatchMatMulFusionPass::CheckTransposeNodeFor950(const GNode& transNode,
                                                              const std::vector<int64_t>& expectedPerm)
{
    std::vector<int64_t> perm;
    if (!GetTransposePermFor950(transNode, perm)) {
        return false;
    }
    return perm == expectedPerm;
}

bool TransposeBatchMatMulFusionPass::GetTransposePermFor950(const GNode& transNode, 
                                                            std::vector<int64_t>& perm)
{
    TensorDesc permDesc;
    if (transNode.GetInputDesc(1, permDesc) != SUCCESS) {
        return false;
    }
    
    Shape permShape = permDesc.GetShape();
    if (permShape.GetDimNum() != 1) {
        return false;
    }
    
    DataType permDtype = permDesc.GetDataType();
    if (permDtype != DT_INT32 && permDtype != DT_INT64) {
        return false;
    }
    
    std::vector<int64_t> permData;
    transNode.GetAttr("perm", permData);
    
    if (permDtype == DT_INT32) {
        for (size_t i = 0; i < permData.size(); ++i) {
            perm.push_back(static_cast<int64_t>(permData[i]));
        }
    } else {
        perm = permData;
    }
    
    return true;
}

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
    uint64_t dtypeSize = (dtype == DT_FLOAT) ? kFloat32Size : kFloat16Size;

    return CheckShapeEqualToMul(platformInfo, dtypeSize, x1Dims, x2Dims) ||
           CheckIterBatchMatmul(platformInfo, dtypeSize, x1Dims, x2Dims);
}

bool TransposeBatchMatMulFusionPass::CheckShapeEqualToMul(const fe::PlatformInfo& platformInfo, 
                                                          uint64_t dtypeSize,
                                                          const std::vector<int64_t>& inputShapeX1,
                                                          const std::vector<int64_t>& inputShapeX2)
{
    uint64_t inputM = inputShapeX1[1];
    uint64_t inputK = inputShapeX1[kDimTwo];
    uint64_t inputN = inputShapeX2[kDimTwo];
    uint64_t batchNum = inputShapeX1[0];

    if (batchNum < kMinBatchSize) return false;
    if (inputK != 1) return false;
    if (inputN > kBlockByteSize / dtypeSize && inputN <= kBlockSize256 / dtypeSize) return false;
    if (inputN == 1) return false;

    uint64_t alignNum = kBlockByteSize / dtypeSize;
    uint64_t alignM = (inputM + alignNum - 1) / alignNum;
    uint64_t alignN = (inputN + alignNum - 1) / alignNum;

    if ((alignM + alignN + alignM * alignN) * dtypeSize > platformInfo.ai_core_spec.ub_size) {
        return false;
    }

    return inputN % (kBlockSize256 / dtypeSize) != 0;
}

bool TransposeBatchMatMulFusionPass::CheckIterBatchMatmul(const fe::PlatformInfo& platformInfo,
                                                          uint64_t dtypeSize,
                                                          const std::vector<int64_t>& inputShapeX1,
                                                          const std::vector<int64_t>& inputShapeX2)
{
    uint64_t inputM = inputShapeX1[1];
    uint64_t inputK = inputShapeX1[kDimTwo];
    uint64_t inputN = inputShapeX2[kDimTwo];
    uint64_t batchNum = inputShapeX1[0];
    uint64_t aicNum = platformInfo.soc_info.ai_core_cnt;

    uint64_t alignM = (inputM + kBasicBlockSize16 - 1) / kBasicBlockSize16;
    uint64_t alignK = (inputK + kBasicBlockSize16 - 1) / kBasicBlockSize16;
    uint64_t alignN = (inputN + kBasicBlockSize16 - 1) / kBasicBlockSize16;

    uint64_t inputSizeOneBatch = (alignM * alignK + alignK * alignN) * dtypeSize;
    uint64_t iterBatch = platformInfo.ai_core_spec.l1_size / inputSizeOneBatch;

    if (iterBatch <= 1) return false;

    uint64_t preCoreBatch = (batchNum + aicNum - 1) / aicNum;
    iterBatch = std::max(std::min(iterBatch, preCoreBatch), 1UL);

    uint64_t iterBatchL0A = platformInfo.ai_core_spec.l0_a_size / kDoubleSize / (alignM * alignK * dtypeSize);
    uint64_t iterBatchL0B = platformInfo.ai_core_spec.l0_b_size / kDoubleSize / (alignK * alignN * dtypeSize);
    uint64_t iterBatchL0C = platformInfo.ai_core_spec.l0_c_size / kDoubleSize / (alignM * alignN * kFloat32Size);
    uint64_t iterBatchL1 = platformInfo.ai_core_spec.l1_size / kDoubleSize / ((alignM * alignK + alignK * alignN) * dtypeSize);

    constexpr double kDefaultBalanceOfBatch = 0.8;
    if (std::min({iterBatchL0A, iterBatchL0B, iterBatchL0C}) < 1UL) {
        double avgIterBatch = static_cast<double>(batchNum) / static_cast<double>(aicNum);
        double actualMaxIterBatch = static_cast<double>(
            (((batchNum + iterBatchL1 - 1) / iterBatchL1) + aicNum - 1) / aicNum * iterBatchL1);
        double balanceRateOfBatch = avgIterBatch / actualMaxIterBatch;
        if (balanceRateOfBatch < kDefaultBalanceOfBatch) {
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
    
    if (inDesc.GetShape().GetDimNum() != kPattern1InputDim || 
        outDesc.GetShape().GetDimNum() != kPattern1InputDim) {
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
    
    if (!CheckTransposeNode(*trans4, kPerm102)) {
        batchSplitFactor_ = 1;
        return;
    }
    
    TensorDesc outDesc3;
    transNode3.GetOutputDesc(0, outDesc3);
    TensorDesc outDesc4;
    trans4->GetOutputDesc(0, outDesc4);
    
    std::vector<int64_t> outShape3 = outDesc3.GetShape().GetDims();
    std::vector<int64_t> outShape4 = outDesc4.GetShape().GetDims();
    
    if (outShape3.size() != kPattern1InputDim || outShape4.size() != kPattern1InputDim) {
        batchSplitFactor_ = 1;
        return;
    }
    
    if (batch_ % outShape4[0] != 0 || outShape3[0] != outShape4[1]) {
        batchSplitFactor_ = 1;
        return;
    }
    
    batchSplitFactor_ = outShape4[0];
    OPS_LOG_D(kPassName.c_str(), "batch_split_factor = %ld", batchSplitFactor_);
}

std::unique_ptr<Graph> TransposeBatchMatMulFusionPass::Replacement(
    const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for TransposeBatchMatMulFusionPass");

    int32_t x1DimNum = static_cast<int32_t>(x1Shape_.GetDimNum());
    
    if (x1DimNum == kPattern1InputDim) {
        return BuildPattern1Replacement(matchResult);
    } else if (x1DimNum == kPattern2InputDim) {
        return BuildPattern2Replacement(matchResult);
    }

    OPS_LOG_E(kPassName.c_str(), "Replacement failed: unexpected input dim");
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
    perms.permX1 = hasTransNode1_ ? kPerm102 : kPerm012;
    perms.permX2 = hasTransNode2_ ? kPerm021 : kPerm012;
    perms.permY = kPerm102;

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

    if (GeUtils::InferShape(*replaceGraph, inferInputShapes) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape failed for pattern1 replacement");
        return nullptr;
    }

    OPS_LOG_D(kPassName.c_str(), "Pattern1 replacement success");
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

    OPS_LOG_D(kPassName.c_str(), "Pattern2: tbmmShapeX1=%ld,%ld,%ld tbmmShapeX2=%ld,%ld,%ld tbmmShapeY=%ld,%ld,%ld",
              tbmmShapeX1_[0], tbmmShapeX1_[1], tbmmShapeX1_[2],
              tbmmShapeX2_[0], tbmmShapeX2_[1], tbmmShapeX2_[2],
              tbmmShapeY_[0], tbmmShapeY_[1], tbmmShapeY_[2]);

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement_pattern2");
    auto rX1 = replaceGraphBuilder.CreateInput(0, "x1", inputDtypes[0], inputFormats[0], tbmmShapeX1_);
    auto rX2 = replaceGraphBuilder.CreateInput(1, "x2", inputDtypes[1], inputFormats[1], tbmmShapeX2_);

    TbmmPerms perms;
    perms.permX1 = kPerm102;
    perms.permX2 = x2TransFlag_ ? kPerm021 : kPerm012;
    perms.permY = kPerm102;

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

    if (GeUtils::InferShape(*replaceGraph, inferInputShapes) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape failed for pattern2 replacement");
        return nullptr;
    }

    OPS_LOG_D(kPassName.c_str(), "Pattern2 replacement success");
    return replaceGraph;
}

REG_FUSION_PASS(TransposeBatchMatMulFusionPass).Stage(CustomPassStage::kAfterInferShape);
}  // namespace ops