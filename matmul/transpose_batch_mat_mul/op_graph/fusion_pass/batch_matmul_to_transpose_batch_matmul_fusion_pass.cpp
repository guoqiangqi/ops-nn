/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_matmul_to_transpose_batch_matmul_fusion_pass.cpp
 * \brief batch_matmul to transpose_batch_matmul fusion pass
 *        (batchmatmul (milan static whitelist) --> transpose_batch_matmul)
 *
 * Pattern1: BatchMatMul(BatchMatMulV2) with optional surrounding Transpose nodes
 *           -> TransposeBatchMatMul
 * Pattern2: BatchMatMul(BatchMatMulV2) with 4D inputs A(B2,B1,1,K) B(1,B1,K,N)/(1,B1,N,K)
 *           -> Reshape + Reshape + TransposeBatchMatMul + Reshape
 */

#include "batch_matmul_to_transpose_batch_matmul_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/graph.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace ge::fusion;

namespace ops {
namespace {

constexpr char kPassName[] = "BatchMatMul2TransposeBatchMatMulFusionPass";
constexpr char kOpTypeBatchMatMul[] = "BatchMatMul";
constexpr char kOpTypeBatchMatMulV2[] = "BatchMatMulV2";
constexpr char kOpTypeTranspose[] = "Transpose";
constexpr char kOpTypeTransposeD[] = "TransposeD";
constexpr char kOpTypeReshape[] = "Reshape";
constexpr char kOpTypeTransposeBatchMatMul[] = "TransposeBatchMatMul";

constexpr int32_t kAllowDim = 3;
constexpr int32_t kPattern2AllowDim = 4;
constexpr int32_t kInputSizeWithoutBias = 2;
constexpr uint64_t kBlockByteSize = 32UL;
constexpr uint64_t kBasicBlockSize16 = 16UL;
constexpr uint64_t kBlockSize256 = 256UL;
constexpr uint64_t kFloat32Size = 4UL;
constexpr uint64_t kFloat16Size = 2UL;
constexpr uint64_t kDbSize = 2UL;
constexpr uint64_t kDimTwo = 2UL;
constexpr uint64_t kHf32EnableBit = 0x40UL;

const std::vector<int64_t> kPerm012 = {0, 1, 2};
const std::vector<int64_t> kPerm102 = {1, 0, 2};
const std::vector<int64_t> kPerm021 = {0, 2, 1};

struct TbmmPerms {
    std::vector<int64_t> permX1;
    std::vector<int64_t> permX2;
    std::vector<int64_t> permY;
};

bool IsType(const GNode& node, const char* type)
{
    AscendString nodeType;
    return node.GetType(nodeType) == GRAPH_SUCCESS && nodeType == type;
}

bool IsBatchMatMulType(const GNode& node)
{
    return IsType(node, kOpTypeBatchMatMul) || IsType(node, kOpTypeBatchMatMulV2);
}

bool IsTransposeType(const GNode& node)
{
    return IsType(node, kOpTypeTranspose) || IsType(node, kOpTypeTransposeD);
}

GNodePtr GetInputNode(const GNode& dstNode, int64_t dstInputPort, int64_t* srcOutputPort = nullptr)
{
    auto [srcNode, resolvedSrcOutputPort] = dstNode.GetInDataNodesAndPortIndexs(dstInputPort);
    if (srcOutputPort != nullptr) {
        *srcOutputPort = resolvedSrcOutputPort;
    }
    return srcNode;
}

GNodePtr GetOutputNode(const GNode& srcNode, int64_t srcOutputPort, int64_t* dstInputPort = nullptr)
{
    auto consumers = srcNode.GetOutDataNodesAndPortIndexs(srcOutputPort);
    if (consumers.empty()) {
        return nullptr;
    }
    if (dstInputPort != nullptr) {
        *dstInputPort = consumers[0].second;
    }
    return consumers[0].first;
}

size_t GetOutputConsumerCount(const GNode& node, int64_t outputPort)
{
    return node.GetOutDataNodesAndPortIndexs(outputPort).size();
}

bool IsUnknownShape(const Shape& shape)
{
    const auto dims = shape.GetDims();
    return std::any_of(dims.begin(), dims.end(), [](const int64_t dim) {
        return dim == ge::UNKNOWN_DIM || dim == ge::UNKNOWN_DIM_NUM || dim < 0;
    });
}

std::string GetPlatform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGW(kPassName, "Get platform info failed.");
        return "";
    }
    static const std::set<std::string> supportPlatList = {"Ascend910B", "Ascend910_93", "Ascend950"};
    const std::string currentPlat = platformInfo.str_info.short_soc_version;
    if (supportPlatList.count(currentPlat) == 0) {
        OP_LOGI(kPassName, "Fusion TransposeBatchMatMul not supported in this platform.");
        return "";
    }
    return currentPlat;
}

bool GetTransposePermFromConst(const GNode& transNode, std::vector<int64_t>& permValue)
{
    ge::Tensor permConst;
    if (transNode.GetInputConstData(1, permConst) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "Get perm const data failed.");
        return false;
    }
    TensorDesc permDesc;
    if (transNode.GetInputDesc(1, permDesc) != GRAPH_SUCCESS) {
        return false;
    }
    auto permShape = permDesc.GetShape().GetDims();
    if (permShape.size() != 1) {
        OP_LOGD(kPassName, "The perm dim size must be 1, now is %zu.", permShape.size());
        return false;
    }
    DataType permDtype = permDesc.GetDataType();
    const uint8_t* permData = permConst.GetData();
    if (permData == nullptr) {
        OP_LOGE(kPassName, "Get perm data failed.");
        return false;
    }
    size_t size = 0;
    if (permDtype == ge::DT_INT32) {
        size = permConst.GetSize() / sizeof(int32_t);
        for (size_t i = 0; i < size; ++i) {
            const int32_t* data = reinterpret_cast<const int32_t*>(permData);
            permValue.push_back(*(data + i));
        }
    } else if (permDtype == ge::DT_INT64) {
        size = permConst.GetSize() / sizeof(int64_t);
        for (size_t i = 0; i < size; ++i) {
            const int64_t* data = reinterpret_cast<const int64_t*>(permData);
            permValue.push_back(*(data + i));
        }
    } else {
        OP_LOGD(kPassName, "Perm dtype is not int32 or int64.");
        return false;
    }
    return true;
}

bool CheckTransposeNode(const GNode& transNode, const std::vector<int64_t>& allowedPerm)
{
    if (!IsTransposeType(transNode)) {
        OP_LOGI(kPassName, "node is not transpose, not support fusion");
        return false;
    }
    std::vector<int64_t> permList;
    const std::string currentPlat = GetPlatform();
    if (currentPlat == "Ascend950") {
        if (!GetTransposePermFromConst(transNode, permList)) {
            OP_LOGI(kPassName, "GetTransposePerm fail");
            return false;
        }
    } else {
        if (transNode.GetAttr("perm", permList) != GRAPH_SUCCESS) {
            OP_LOGI(kPassName, "Get perm attr failed.");
            return false;
        }
    }
    if (permList != allowedPerm) {
        OP_LOGI(kPassName, "perm list not support, not support fusion");
        return false;
    }
    return true;
}

bool CheckReshapeNode(const GNode& reshapeNode)
{
    if (!IsType(reshapeNode, kOpTypeReshape)) {
        OP_LOGI(kPassName, "reshape_node type match failed.");
        return false;
    }
    if (GetOutputConsumerCount(reshapeNode, 0) > 1) {
        OP_LOGI(kPassName, "reshape_node links to more than one node.");
        return false;
    }
    TensorDesc reshapeInDesc;
    TensorDesc reshapeOutDesc;
    if (reshapeNode.GetInputDesc(0, reshapeInDesc) != GRAPH_SUCCESS ||
        reshapeNode.GetOutputDesc(0, reshapeOutDesc) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "InputDesc/OutputDesc of reshape_node must not be null.");
        return false;
    }
    bool validReshapePattern = reshapeInDesc.GetShape().GetDimNum() == kAllowDim &&
                               reshapeOutDesc.GetShape().GetDimNum() == kAllowDim;
    if (!validReshapePattern) {
        OP_LOGI(kPassName, "reshape pattern of reshape_node is not as expected.");
        return false;
    }
    return true;
}

bool CheckShapeEqualToMul(const fe::PlatformInfo& platformInfo, uint64_t dtypeSize,
                          const std::vector<int64_t>& inputShapeX1, const std::vector<int64_t>& inputShapeX2)
{
    uint64_t inputM = static_cast<uint64_t>(inputShapeX1[1]);
    uint64_t inputK = static_cast<uint64_t>(inputShapeX1[kDimTwo]);
    uint64_t inputN = static_cast<uint64_t>(inputShapeX2[kDimTwo]);
    uint64_t batchNum = static_cast<uint64_t>(inputShapeX1[0]);
    constexpr uint64_t minBatchSize = 128UL;
    if (batchNum < minBatchSize) {
        return false;
    }
    if (inputK != 1UL) {
        return false;
    }
    if (inputN > kBlockByteSize / dtypeSize && inputN <= kBlockSize256 / dtypeSize) {
        return false;
    }
    if (inputN == 1UL) {
        return false;
    }
    uint64_t alignNum = kBlockByteSize / dtypeSize;
    uint64_t alignM = (inputM + alignNum - 1UL) / alignNum * alignNum;
    uint64_t alignN = (inputN + alignNum - 1UL) / alignNum * alignNum;
    if (static_cast<uint64_t>((alignM + alignN + alignM * alignN) * dtypeSize) >
        platformInfo.ai_core_spec.ub_size) {
        return false;
    }
    return inputN % (kBlockSize256 / dtypeSize) != 0UL;
}

bool CheckIterBatchMatmul(const fe::PlatformInfo& platformInfo, uint64_t dtypeSize,
                          const std::vector<int64_t>& inputShapeX1, const std::vector<int64_t>& inputShapeX2)
{
    uint64_t inputM = static_cast<uint64_t>(inputShapeX1[1]);
    uint64_t inputK = static_cast<uint64_t>(inputShapeX1[kDimTwo]);
    uint64_t inputN = static_cast<uint64_t>(inputShapeX2[kDimTwo]);
    uint64_t batchNum = static_cast<uint64_t>(inputShapeX1[0]);
    uint64_t aicNum = static_cast<uint64_t>(platformInfo.soc_info.ai_core_cnt);
    uint64_t alignM = (inputM + kBasicBlockSize16 - 1UL) / kBasicBlockSize16 * kBasicBlockSize16;
    uint64_t alignK = (inputK + kBasicBlockSize16 - 1UL) / kBasicBlockSize16 * kBasicBlockSize16;
    uint64_t alignN = (inputN + kBasicBlockSize16 - 1UL) / kBasicBlockSize16 * kBasicBlockSize16;
    uint64_t inputSizeOneBatch = (alignM * alignK + alignK * alignN) * dtypeSize;
    uint64_t iterBatch = platformInfo.ai_core_spec.l1_size / inputSizeOneBatch;
    if (iterBatch > 1UL) {
        uint64_t preCoreBatch = (batchNum + aicNum - 1UL) / aicNum;
        iterBatch = std::max(std::min(iterBatch, preCoreBatch), 1UL);
    }
    if (iterBatch <= 1UL) {
        return false;
    }
    uint64_t iterBatchL0A =
        (platformInfo.ai_core_spec.l0_a_size / kDbSize) / (alignM * alignK * dtypeSize);
    uint64_t iterBatchL0B =
        (platformInfo.ai_core_spec.l0_b_size / kDbSize) / (alignK * alignN * dtypeSize);
    uint64_t iterBatchL0C =
        (platformInfo.ai_core_spec.l0_c_size / kDbSize) / (alignM * alignN * kFloat32Size);
    uint64_t iterBatchL1 = (platformInfo.ai_core_spec.l1_size / kDbSize) /
                           ((alignM * alignK + alignK * alignN) * dtypeSize);
    constexpr double defaultBalanceOfBatch = 0.8;
    if (std::min({iterBatchL0A, iterBatchL0B, iterBatchL0C}) < 1UL) {
        double avgIterBatch = static_cast<double>(batchNum) / static_cast<double>(aicNum);
        double actualMaxIterBatch = static_cast<double>(
            (((batchNum + iterBatchL1 - 1UL) / iterBatchL1 + aicNum - 1UL) / aicNum) * iterBatchL1);
        double balanceRateOfBatch = avgIterBatch / actualMaxIterBatch;
        if (balanceRateOfBatch < defaultBalanceOfBatch) {
            return false;
        }
    }
    return true;
}

bool CheckOptimizedBatch(const GNode& bmmNode)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGW(kPassName, "Get platform info failed.");
        return false;
    }
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    bmmNode.GetInputDesc(0, x1Desc);
    bmmNode.GetInputDesc(1, x2Desc);
    auto inputShapeX1 = x1Desc.GetShape().GetDims();
    auto inputShapeX2 = x2Desc.GetShape().GetDims();
    uint64_t dtypeSize = x1Desc.GetDataType() == ge::DT_FLOAT ? kFloat32Size : kFloat16Size;
    return CheckShapeEqualToMul(platformInfo, dtypeSize, inputShapeX1, inputShapeX2) ||
           CheckIterBatchMatmul(platformInfo, dtypeSize, inputShapeX1, inputShapeX2);
}

bool GetBatchSplitFactor(const GNode& bmmNode, int64_t& batchSplitFactor, int64_t batch)
{
    batchSplitFactor = 1;
    auto transNode3 = GetOutputNode(bmmNode, 0);
    if (transNode3 == nullptr) {
        return false;
    }
    TensorDesc outputDescTrans3;
    if (transNode3->GetOutputDesc(0, outputDescTrans3) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "OutputDesc of trans_node_3 must not be null.");
        return false;
    }
    auto outShapeTrans3 = outputDescTrans3.GetShape().GetDims();

    auto reshapeNode1 = GetOutputNode(*transNode3, 0);
    if (reshapeNode1 == nullptr || !CheckReshapeNode(*reshapeNode1)) {
        OP_LOGI(kPassName, "reshape_node_1 is not as expected.");
        return false;
    }
    auto reshapeNode2 = GetOutputNode(*reshapeNode1, 0);
    if (reshapeNode2 == nullptr || !CheckReshapeNode(*reshapeNode2)) {
        OP_LOGI(kPassName, "reshape_node_2 is not as expected.");
        return false;
    }
    auto transNode4 = GetOutputNode(*reshapeNode2, 0);
    if (transNode4 == nullptr || !CheckTransposeNode(*transNode4, kPerm102)) {
        OP_LOGI(kPassName, "trans_node_4 is not as expected.");
        return false;
    }
    TensorDesc outputDescTrans4;
    if (transNode4->GetOutputDesc(0, outputDescTrans4) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "OutputDesc of trans_node_4 must not be null.");
        return false;
    }
    auto outShapeTrans4 = outputDescTrans4.GetShape().GetDims();
    if (outputDescTrans3.GetShape().GetDimNum() != kAllowDim ||
        outputDescTrans4.GetShape().GetDimNum() != kAllowDim) {
        OP_LOGI(kPassName, "output dim num of trans_node should be 3");
        return false;
    }
    if (batch % outShapeTrans4[0] != 0 || outShapeTrans3[0] != outShapeTrans4[1]) {
        OP_LOGI(kPassName, "the firstdim of out_shape[%ld] should be factor of batch[%ld], "
                "and m_dim[%ld] should not be splited.", outShapeTrans4[0], batch, outShapeTrans4[1]);
        return false;
    }
    batchSplitFactor = outShapeTrans4[0];
    return true;
}

bool CopyOtherAttrs(const GNode& srcNode, GNode& dstNode)
{
    int64_t opImplModeEnum = 0;
    if (srcNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) == GRAPH_SUCCESS) {
        if (dstNode.SetAttr("_op_impl_mode_enum", opImplModeEnum) != GRAPH_SUCCESS) {
            OP_LOGE(kPassName, "Set _op_impl_mode_enum failed.");
            return false;
        }
    }
    auto copyStringAttr = [&](const char* attrName) -> bool {
        AscendString attrValue;
        if (srcNode.GetAttr(attrName, attrValue) == GRAPH_SUCCESS) {
            if (dstNode.SetAttr(attrName, attrValue) != GRAPH_SUCCESS) {
                OP_LOGE(kPassName, "Set %s failed.", attrName);
                return false;
            }
        }
        return true;
    };
    if (!copyStringAttr("_user_stream_label")) { return false; }
    if (!copyStringAttr("_user_stream_priority")) { return false; }
    if (!copyStringAttr("_super_kernel_scope")) { return false; }
    if (!copyStringAttr("_super_kernel_options")) { return false; }
    if (!copyStringAttr("_op_aicore_num")) { return false; }
    if (!copyStringAttr("_op_vectorcore_num")) { return false; }
    int64_t enableUncache = 0;
    if (srcNode.GetAttr("enable_uncache", enableUncache) == GRAPH_SUCCESS) {
        if (dstNode.SetAttr("enable_uncache", enableUncache) != GRAPH_SUCCESS) {
            OP_LOGE(kPassName, "Set enable_uncache failed.");
            return false;
        }
    }
    return true;
}

bool SetGeIrAttrs(GNode& tbmmNode, const GNode& bmmNode, const TbmmPerms& perms, int64_t batchSplitFactor)
{
    auto permX1 = perms.permX1;
    auto permX2 = perms.permX2;
    auto permY = perms.permY;
    if (tbmmNode.SetAttr("perm_x1", permX1) != GRAPH_SUCCESS) {
        OP_LOGE(kPassName, "Set perm_x1 unsuccessfully.");
        return false;
    }
    if (tbmmNode.SetAttr("perm_x2", permX2) != GRAPH_SUCCESS) {
        OP_LOGE(kPassName, "Set perm_x2 unsuccessfully.");
        return false;
    }
    if (tbmmNode.SetAttr("perm_y", permY) != GRAPH_SUCCESS) {
        OP_LOGE(kPassName, "Set perm_y unsuccessfully.");
        return false;
    }
    if (tbmmNode.SetAttr("batch_split_factor", batchSplitFactor) != GRAPH_SUCCESS) {
        OP_LOGE(kPassName, "Set batch_split_factor unsuccessfully.");
        return false;
    }
    int64_t opImplModeEnum = 0;
    if (bmmNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) == GRAPH_SUCCESS) {
        bool enableHf32 = (static_cast<uint64_t>(opImplModeEnum) & kHf32EnableBit) != 0UL;
        OP_LOGI(kPassName, "BMM enable_hf32: %d.", enableHf32);
        if (tbmmNode.SetAttr("enable_hf32", enableHf32) != GRAPH_SUCCESS) {
            OP_LOGE(kPassName, "Set enable_hf32 for TBMM unsuccessfully.");
            return false;
        }
    } else {
        OP_LOGW(kPassName, "Get _op_impl_mode_enum from BMM unsuccessfully.");
    }
    return true;
}

GNode CreateTransposeBatchMatMulNode(Graph* graph, const std::string& name)
{
    return es::CompliantNodeBuilder(graph)
        .OpType(kOpTypeTransposeBatchMatMul)
        .Name(name.c_str())
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"scale", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"perm_x1", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"perm_x2", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"perm_y", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"enable_hf32", es::CompliantNodeBuilder::kEsAttrRequired, "Bool", AttrValue()},
            {"batch_split_factor", es::CompliantNodeBuilder::kEsAttrRequired, "Int", AttrValue()},
        })
        .Build();
}

GNode CreateReshapeNode(Graph* graph, const std::string& name, const TensorDesc& inDesc, const TensorDesc& outDesc,
                        const std::vector<int64_t>& shapeAttr)
{
    auto reshapeNode = es::CompliantNodeBuilder(graph)
        .OpType(kOpTypeReshape)
        .Name(name.c_str())
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    reshapeNode.UpdateInputDesc(0, inDesc);
    reshapeNode.UpdateOutputDesc(0, outDesc);
    auto shapeAttrCopy = shapeAttr;
    reshapeNode.SetAttr("shape", shapeAttrCopy);
    return reshapeNode;
}

bool RemoveNodeFully(const GraphPtr& graph, GNode& node)
{
    auto inputSize = node.GetInputsSize();
    for (size_t port = 0; port < inputSize; ++port) {
        auto [srcNode, srcPort] = node.GetInDataNodesAndPortIndexs(static_cast<int64_t>(port));
        if (srcNode != nullptr) {
            graph->RemoveEdge(*srcNode, srcPort, node, port);
        }
    }
    auto outputSize = node.GetOutputsSize();
    for (size_t port = 0; port < outputSize; ++port) {
        auto consumers = node.GetOutDataNodesAndPortIndexs(static_cast<int64_t>(port));
        for (auto& [consumer, inPort] : consumers) {
            graph->RemoveEdge(node, port, *consumer, inPort);
        }
    }
    return graph->RemoveNode(node) == GRAPH_SUCCESS;
}

bool RemoveNodeFully(const GraphPtr& graph, const GNodePtr& node)
{
    if (node == nullptr) {
        return true;
    }
    auto& ref = *node;
    return RemoveNodeFully(graph, ref);
}

// ==================== Pattern1 Check ====================

bool CheckBatchMatMulNodePattern1(const GNode& bmmNode, GNodePtr& transNode1, const std::string& currentPlat,
                                  int64_t& batchSplitFactor, int64_t& batch)
{
    bool x1TransFlag = false;
    bool x2TransFlag = false;
    bmmNode.GetAttr("adj_x1", x1TransFlag);
    bmmNode.GetAttr("adj_x2", x2TransFlag);
    if (x1TransFlag || x2TransFlag) {
        OP_LOGI(kPassName, "bmm node's attr only support no trans");
        return false;
    }

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    bmmNode.GetInputDesc(0, x1Desc);
    bmmNode.GetInputDesc(1, x2Desc);
    bmmNode.GetOutputDesc(0, outputDesc);

    bool isDynamic = IsUnknownShape(x1Desc.GetShape()) || IsUnknownShape(x2Desc.GetShape()) ||
                     IsUnknownShape(outputDesc.GetShape());
    if (isDynamic) {
        OP_LOGI(kPassName, "only support static shape");
        return false;
    }

    bool isBf16Fp16Fp32 = (ge::DT_FLOAT == x1Desc.GetDataType() || ge::DT_FLOAT16 == x1Desc.GetDataType() ||
                           ge::DT_BF16 == x1Desc.GetDataType()) &&
                          x1Desc.GetDataType() == x2Desc.GetDataType() &&
                          x1Desc.GetDataType() == outputDesc.GetDataType();
    if (!isBf16Fp16Fp32) {
        OP_LOGI(kPassName, "only support bf16/fp16/fp32");
        return false;
    }

    if (x1Desc.GetShape().GetDimNum() != kAllowDim || x2Desc.GetShape().GetDimNum() != kAllowDim) {
        OP_LOGI(kPassName, "input shape dim is not as expected");
        return false;
    }

    auto inputShapeX2 = x2Desc.GetShape().GetDims();
    batch = inputShapeX2[0];

    if (bmmNode.GetInputsSize() > kInputSizeWithoutBias) {
        OP_LOGI(kPassName, "tbmm unsupport bias");
        return false;
    }

    if (currentPlat != "Ascend950") {
        int64_t inputK = inputShapeX2[1];
        int64_t inputN = inputShapeX2[2];
        bool isFp32 = x1Desc.GetDataType() == ge::DT_FLOAT &&
                      x1Desc.GetDataType() == x2Desc.GetDataType() &&
                      x1Desc.GetDataType() == outputDesc.GetDataType();
        bool supportKN = inputK % 128 == 0 && inputN % 128 == 0 && batch < 65536;
        if (isFp32 && transNode1 != nullptr) {
            supportKN = true;
        }
        bool supportTransNode1 = supportKN && batch * inputK < 65536 && batch < 65536;
        bool notSupportTransNode1 = supportKN && batch * inputK >= 65536 && inputK < 65536;
        if (notSupportTransNode1) {
            transNode1 = nullptr;
        }
        if (!(supportTransNode1 || notSupportTransNode1)) {
            OP_LOGI(kPassName, "bmm node's shape not support fusion");
            return false;
        }
    } else {
        if (transNode1 == nullptr && CheckOptimizedBatch(bmmNode)) {
            OP_LOGI(kPassName, "bmm node's shape not support fusion.");
            return false;
        }
    }

    batchSplitFactor = 1;
    GetBatchSplitFactor(bmmNode, batchSplitFactor, batch);
    return true;
}

// ==================== Pattern2 Check ====================

bool CheckBatchMatMulNodePattern2(const GNode& bmmNode)
{
    bool x1TransFlag = false;
    bmmNode.GetAttr("adj_x1", x1TransFlag);
    if (x1TransFlag) {
        OP_LOGI(kPassName, "bmm node's attr not support A trans");
        return false;
    }

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    bmmNode.GetInputDesc(0, x1Desc);
    bmmNode.GetInputDesc(1, x2Desc);
    bmmNode.GetOutputDesc(0, outputDesc);

    bool isDynamic = IsUnknownShape(x1Desc.GetShape()) || IsUnknownShape(x2Desc.GetShape()) ||
                     IsUnknownShape(outputDesc.GetShape());
    if (isDynamic) {
        OP_LOGI(kPassName, "only support static shape");
        return false;
    }

    bool isFp32 = (ge::DT_FLOAT == x1Desc.GetDataType()) &&
                  x1Desc.GetDataType() == x2Desc.GetDataType() &&
                  x1Desc.GetDataType() == outputDesc.GetDataType();
    if (!isFp32) {
        OP_LOGI(kPassName, "only support fp32");
        return false;
    }

    if (x1Desc.GetShape().GetDimNum() != kPattern2AllowDim || x2Desc.GetShape().GetDimNum() != kPattern2AllowDim) {
        OP_LOGI(kPassName, "input shape dim is not as expected, expected 4");
        return false;
    }

    auto inputShapeX1 = x1Desc.GetShape().GetDims();
    auto inputShapeX2 = x2Desc.GetShape().GetDims();
    if (inputShapeX1[2] != 1 || inputShapeX2[0] != 1 ||
        inputShapeX1[1] != inputShapeX2[1] ||
        (inputShapeX1[3] != inputShapeX2[2] && inputShapeX1[3] != inputShapeX2[3])) {
        OP_LOGI(kPassName, "input shape must A(B2,B1,1,K) B(1,B1,K,N)/(1,B1,N,K)");
        return false;
    }

    const std::string currentPlat = GetPlatform();
    bool supportInnerAxis = (currentPlat == "Ascend950" || inputShapeX1[1] * inputShapeX1[3] < 65536);
    if (!supportInnerAxis) {
        OP_LOGI(kPassName, "inner axis must <65536");
        return false;
    }

    if (bmmNode.GetInputsSize() > kInputSizeWithoutBias) {
        OP_LOGI(kPassName, "tbmm unsupport bias");
        return false;
    }

    return true;
}

bool CheckPattern2Limit(const GNode& bmmNode)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    bmmNode.GetInputDesc(0, x1Desc);
    bmmNode.GetInputDesc(1, x2Desc);
    bmmNode.GetOutputDesc(0, outputDesc);

    if (x1Desc.GetShape().GetDimNum() != kPattern2AllowDim || x2Desc.GetShape().GetDimNum() != kPattern2AllowDim) {
        return false;
    }
    auto inputShapeX1 = x1Desc.GetShape().GetDims();
    auto inputShapeX2 = x2Desc.GetShape().GetDims();
    if (inputShapeX1[2] != 1 || inputShapeX2[0] != 1 ||
        inputShapeX1[1] != inputShapeX2[1] ||
        (inputShapeX1[3] != inputShapeX2[2] && inputShapeX1[3] != inputShapeX2[3])) {
        return false;
    }
    if (x1Desc.GetDataType() != ge::DT_FLOAT ||
        x1Desc.GetDataType() != x2Desc.GetDataType() ||
        x1Desc.GetDataType() != outputDesc.GetDataType()) {
        return false;
    }
    return true;
}

// ==================== Pattern1 Fusion ====================

Status DoFusionPattern1(const GraphPtr& graph, GNode& bmmNode, const std::string& currentPlat,
                        CustomPassContext& passContext)
{
    OP_LOGI(kPassName, "Begin DoFusionPattern1.");

    // Get trans_node_1 (input0's producer) and trans_node_2 (input1's producer)
    auto transNode1 = GetInputNode(bmmNode, 0);
    auto transNode2 = GetInputNode(bmmNode, 1);

    // Check trans_node_1: must be perm=[1,0,2] or set to nullptr
    if (transNode1 == nullptr || !CheckTransposeNode(*transNode1, kPerm102)) {
        transNode1 = nullptr;
    }

    // Check trans_node_2
    bool x2TransFlag = false;
    if (currentPlat != "Ascend950") {
        transNode2 = nullptr;
    } else {
        //不支持perm_x1[0,2,1]场景的融合
        if (transNode1 != nullptr && CheckTransposeNode(*transNode1, kPerm021)) {
            OP_LOGI(kPassName, "bmm node's attr not support A trans");
            return GRAPH_NOT_CHANGED;
        }
        //支持perm_x2[0,2,1]场景的融合
        if (transNode2 != nullptr && CheckTransposeNode(*transNode2, kPerm021) &&
            GetOutputConsumerCount(*transNode2, 0) == 1) {
            x2TransFlag = true;
        } else {
            transNode2 = nullptr;
        }
    }

    // Get trans_node_3 (output0's consumer): must be perm=[1,0,2] Transpose
    auto transNode3 = GetOutputNode(bmmNode, 0);
    if (transNode3 == nullptr || !CheckTransposeNode(*transNode3, kPerm102)) {
        OP_LOGI(kPassName, "bmm output node is invalid, not support fusion");
        return GRAPH_NOT_CHANGED;
    }

    // If trans_node_1 has multiple consumers, set to nullptr
    if (transNode1 != nullptr && GetOutputConsumerCount(*transNode1, 0) > 1) {
        transNode1 = nullptr;
    }

    int64_t batchSplitFactor = 1;
    int64_t batch = 1;
    if (!CheckBatchMatMulNodePattern1(bmmNode, transNode1, currentPlat, batchSplitFactor, batch)) {
        OP_LOGI(kPassName, "Parameter[bmm_node] should not be changed.");
        return GRAPH_NOT_CHANGED;
    }

    AscendString bmmName;
    bmmNode.GetName(bmmName);
    std::string tbmmName = std::string(bmmName.GetString()) + "_to_tranpose_batch_matmul";

    auto tbmmNode = CreateTransposeBatchMatMulNode(graph.get(), tbmmName);

    // Set input/output descs
    TensorDesc tbmmInput1Desc;
    if (transNode1 != nullptr) {
        transNode1->GetInputDesc(0, tbmmInput1Desc);
    } else {
        bmmNode.GetInputDesc(0, tbmmInput1Desc);
    }
    tbmmNode.UpdateInputDesc(0, tbmmInput1Desc);

    TensorDesc tbmmInput2Desc;
    if (transNode2 != nullptr) {
        transNode2->GetInputDesc(0, tbmmInput2Desc);
    } else {
        bmmNode.GetInputDesc(1, tbmmInput2Desc);
    }
    tbmmNode.UpdateInputDesc(1, tbmmInput2Desc);

    TensorDesc tbmmOutputDesc;
    transNode3->GetOutputDesc(0, tbmmOutputDesc);
    tbmmNode.UpdateOutputDesc(0, tbmmOutputDesc);

    // Set perms
    TbmmPerms perms = {kPerm012, kPerm012, kPerm102};
    if (transNode1 != nullptr) {
        perms.permX1 = kPerm102;
    }
    if (transNode2 != nullptr) {
        perms.permX2 = kPerm021;
    }

    if (!SetGeIrAttrs(tbmmNode, bmmNode, perms, batchSplitFactor)) {
        OP_LOGE(kPassName, "Set geir attrs failed.");
        return FAILED;
    }
    if (!CopyOtherAttrs(bmmNode, tbmmNode)) {
        OP_LOGE(kPassName, "Copy other attrs failed.");
        return FAILED;
    }

    // Report fusion result before removing any nodes
    std::vector<GNode> nodesBeforeFuse;
    nodesBeforeFuse.emplace_back(bmmNode);
    nodesBeforeFuse.emplace_back(*transNode3);
    if (transNode1 != nullptr) {
        nodesBeforeFuse.emplace_back(*transNode1);
    }
    if (transNode2 != nullptr) {
        nodesBeforeFuse.emplace_back(*transNode2);
    }
    if (ge::fusion::GraphFuseInspectorUtils::ReportFuse != nullptr) {
        if (ge::fusion::GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, {tbmmNode}, passContext) != SUCCESS) {
            OP_LOGW(kPassName, "Failed to report fusion result.");
        }
    }

    // Relink input edges
    int64_t srcOutPort1 = 0;
    auto srcNode1 = (transNode1 != nullptr) ? GetInputNode(*transNode1, 0, &srcOutPort1)
                                             : GetInputNode(bmmNode, 0, &srcOutPort1);
    if (srcNode1 != nullptr) {
        if (transNode1 != nullptr) {
            graph->RemoveEdge(*srcNode1, srcOutPort1, *transNode1, 0);
            graph->RemoveEdge(*transNode1, 0, bmmNode, 0);
        } else {
            graph->RemoveEdge(*srcNode1, srcOutPort1, bmmNode, 0);
        }
        graph->AddDataEdge(*srcNode1, srcOutPort1, tbmmNode, 0);
    }

    int64_t srcOutPort2 = 0;
    auto srcNode2 = (transNode2 != nullptr) ? GetInputNode(*transNode2, 0, &srcOutPort2)
                                             : GetInputNode(bmmNode, 1, &srcOutPort2);
    if (srcNode2 != nullptr) {
        if (transNode2 != nullptr) {
            graph->RemoveEdge(*srcNode2, srcOutPort2, *transNode2, 0);
            graph->RemoveEdge(*transNode2, 0, bmmNode, 1);
        } else {
            graph->RemoveEdge(*srcNode2, srcOutPort2, bmmNode, 1);
        }
        graph->AddDataEdge(*srcNode2, srcOutPort2, tbmmNode, 1);
    }

    // Process batch split: if batch_split_factor > 1, remove downstream reshape/transpose chain
    if (batchSplitFactor > 1) {
        auto reshapeNode1 = GetOutputNode(*transNode3, 0);
        auto reshapeNode2 = (reshapeNode1 != nullptr) ? GetOutputNode(*reshapeNode1, 0) : nullptr;
        auto transNode4 = (reshapeNode2 != nullptr) ? GetOutputNode(*reshapeNode2, 0) : nullptr;

        if (transNode4 != nullptr) {
            // Update tbmm output desc to transNode4's output desc
            TensorDesc transNode4OutDesc;
            transNode4->GetOutputDesc(0, transNode4OutDesc);
            tbmmNode.UpdateOutputDesc(0, transNode4OutDesc);
            // Relink: transNode4's downstream consumers connect to tbmmNode
            auto transNode4Consumers = transNode4->GetOutDataNodesAndPortIndexs(0);
            for (auto& [consumer, inPort] : transNode4Consumers) {
                graph->RemoveEdge(*transNode4, 0, *consumer, inPort);
                graph->AddDataEdge(tbmmNode, 0, *consumer, inPort);
            }
        }

        // Remove transNode3, reshapeNode1, reshapeNode2, transNode4
        RemoveNodeFully(graph, transNode3);
        if (reshapeNode1 != nullptr) {
            RemoveNodeFully(graph, reshapeNode1);
        }
        if (reshapeNode2 != nullptr) {
            RemoveNodeFully(graph, reshapeNode2);
        }
        if (transNode4 != nullptr) {
            RemoveNodeFully(graph, transNode4);
        }
    } else {
        // Relink: transNode3's downstream consumers should connect to tbmmNode
        auto transNode3Consumers = transNode3->GetOutDataNodesAndPortIndexs(0);
        for (auto& [consumer, inPort] : transNode3Consumers) {
            graph->RemoveEdge(*transNode3, 0, *consumer, inPort);
            graph->AddDataEdge(tbmmNode, 0, *consumer, inPort);
        }
        RemoveNodeFully(graph, transNode3);
    }

    // Remove old nodes
    RemoveNodeFully(graph, transNode1);
    RemoveNodeFully(graph, transNode2);
    RemoveNodeFully(graph, bmmNode);

    OP_LOGI(kPassName, "batchmatmul to transposeBatchmatmul pattern1 fusion success!");
    return SUCCESS;
}

// ==================== Pattern2 Fusion ====================

Status DoFusionPattern2(const GraphPtr& graph, GNode& bmmNode,
                        CustomPassContext& passContext)
{
    OP_LOGI(kPassName, "Begin DoFusionPattern2.");

    if (!CheckBatchMatMulNodePattern2(bmmNode)) {
        OP_LOGI(kPassName, "Parameter[bmm_node] should not be changed.");
        return GRAPH_NOT_CHANGED;
    }

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    bmmNode.GetInputDesc(0, x1Desc);
    bmmNode.GetInputDesc(1, x2Desc);
    bmmNode.GetOutputDesc(0, outputDesc);

    auto shapeX1 = x1Desc.GetShape().GetDims();
    auto shapeX2 = x2Desc.GetShape().GetDims();
    auto shapeY = outputDesc.GetShape().GetDims();

    std::vector<int64_t> tbmmShapeX1 = {shapeX1[0], shapeX1[1], shapeX1[3]};
    std::vector<int64_t> tbmmShapeX2 = {shapeX2[1], shapeX2[2], shapeX2[3]};
    std::vector<int64_t> tbmmShapeY = {shapeY[0], shapeY[1], shapeY[3]};

    AscendString bmmName;
    bmmNode.GetName(bmmName);
    std::string namePrefix = std::string(bmmName.GetString()) + "_cann";

    // Create reshape1: x1 [B2,B1,1,K] -> [B2,B1,K]
    int64_t srcOutPort1 = 0;
    auto srcNode1 = GetInputNode(bmmNode, 0, &srcOutPort1);
    if (srcNode1 == nullptr) {
        OP_LOGE(kPassName, "Failed to get x1 source node.");
        return FAILED;
    }
    TensorDesc srcOut1Desc;
    srcNode1->GetOutputDesc(srcOutPort1, srcOut1Desc);
    TensorDesc reshape1OutDesc = srcOut1Desc;
    reshape1OutDesc.SetShape(ge::Shape(tbmmShapeX1));
    reshape1OutDesc.SetOriginShape(ge::Shape(tbmmShapeX1));
    auto reshape1Node = CreateReshapeNode(graph.get(), namePrefix + "_Reshape_0", srcOut1Desc, reshape1OutDesc,
                                          tbmmShapeX1);
    graph->RemoveEdge(*srcNode1, srcOutPort1, bmmNode, 0);
    graph->AddDataEdge(*srcNode1, srcOutPort1, reshape1Node, 0);

    // Create reshape2: x2 [1,B1,K,N] -> [B1,K,N]
    int64_t srcOutPort2 = 0;
    auto srcNode2 = GetInputNode(bmmNode, 1, &srcOutPort2);
    if (srcNode2 == nullptr) {
        OP_LOGE(kPassName, "Failed to get x2 source node.");
        return FAILED;
    }
    TensorDesc srcOut2Desc;
    srcNode2->GetOutputDesc(srcOutPort2, srcOut2Desc);
    TensorDesc reshape2OutDesc = srcOut2Desc;
    reshape2OutDesc.SetShape(ge::Shape(tbmmShapeX2));
    reshape2OutDesc.SetOriginShape(ge::Shape(tbmmShapeX2));
    auto reshape2Node = CreateReshapeNode(graph.get(), namePrefix + "_Reshape_1", srcOut2Desc, reshape2OutDesc,
                                          tbmmShapeX2);
    graph->RemoveEdge(*srcNode2, srcOutPort2, bmmNode, 1);
    graph->AddDataEdge(*srcNode2, srcOutPort2, reshape2Node, 0);

    // Create TransposeBatchMatMul node
    std::string tbmmName = std::string(bmmName.GetString()) + "_to_tranpose_batch_matmul";
    auto tbmmNode = CreateTransposeBatchMatMulNode(graph.get(), tbmmName);
    tbmmNode.UpdateInputDesc(0, reshape1OutDesc);
    tbmmNode.UpdateInputDesc(1, reshape2OutDesc);
    TensorDesc tbmmOutDesc = outputDesc;
    tbmmOutDesc.SetShape(ge::Shape(tbmmShapeY));
    tbmmOutDesc.SetOriginShape(ge::Shape(tbmmShapeY));
    tbmmNode.UpdateOutputDesc(0, tbmmOutDesc);
    graph->AddDataEdge(reshape1Node, 0, tbmmNode, 0);
    graph->AddDataEdge(reshape2Node, 0, tbmmNode, 1);

    // Create reshape3: y [B2,B1,N] -> [B2,B1,1,N]
    TensorDesc reshape3InDesc = tbmmOutDesc;
    TensorDesc reshape3OutDesc = outputDesc;
    auto reshape3Node = CreateReshapeNode(graph.get(), namePrefix + "_Reshape_3", reshape3InDesc, reshape3OutDesc,
                                          shapeY);
    graph->AddDataEdge(tbmmNode, 0, reshape3Node, 0);

    // Relink bmm output consumers to reshape3
    auto bmmConsumers = bmmNode.GetOutDataNodesAndPortIndexs(0);
    for (auto& [consumer, inPort] : bmmConsumers) {
        graph->RemoveEdge(bmmNode, 0, *consumer, inPort);
        graph->AddDataEdge(reshape3Node, 0, *consumer, inPort);
    }

    // Set perms
    bool x2TransFlag = false;
    bmmNode.GetAttr("adj_x2", x2TransFlag);
    TbmmPerms perms = {kPerm102, kPerm012, kPerm102};
    if (x2TransFlag) {
        perms.permX2 = kPerm021;
    }

    if (!SetGeIrAttrs(tbmmNode, bmmNode, perms, 1)) {
        OP_LOGE(kPassName, "Set geir attrs failed.");
        return FAILED;
    }
    if (!CopyOtherAttrs(bmmNode, tbmmNode)) {
        OP_LOGE(kPassName, "Copy other attrs failed.");
        return FAILED;
    }

    // Remove bmm node
    std::vector<GNode> nodesBeforeFuse = {bmmNode};
    if (ge::fusion::GraphFuseInspectorUtils::ReportFuse != nullptr) {
        if (ge::fusion::GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, {tbmmNode, reshape1Node, reshape2Node,
                            reshape3Node}, passContext) != SUCCESS) {
            OP_LOGW(kPassName, "Failed to report fusion result.");
        }
    }

    RemoveNodeFully(graph, bmmNode);

    OP_LOGI(kPassName, "batchmatmul to transposeBatchmatmul pattern2 fusion success!");
    return SUCCESS;
}

// ==================== Main Entry ====================

Status ProcessBatchMatMulNode(const GraphPtr& graph, GNode& bmmNode,
                             CustomPassContext& passContext)
{
    const std::string currentPlat = GetPlatform();
    if (currentPlat.empty()) {
        OP_LOGI(kPassName, "platform limit.");
        return GRAPH_NOT_CHANGED;
    }

    if (CheckPattern2Limit(bmmNode)) {
        return DoFusionPattern2(graph, bmmNode, passContext);
    }
    return DoFusionPattern1(graph, bmmNode, currentPlat, passContext);
}

} // namespace

Status BatchMatMul2TransposeBatchMatMulFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    OP_LOGD(kPassName, "Enter BatchMatMul2TransposeBatchMatMulFusionPass.");
    if (graph == nullptr || !graph->IsValid()) {
        OP_LOGW(kPassName, "Graph is null or invalid, skip fusion pass.");
        return GRAPH_NOT_CHANGED;
    }

    passContext.SetPassName(kPassName);

    std::vector<GNode> bmmNodeList;
    for (auto& node : graph->GetDirectNode()) {
        if (IsBatchMatMulType(node)) {
            bmmNodeList.emplace_back(node);
        }
    }
    if (bmmNodeList.empty()) {
        OP_LOGD(kPassName, "No BatchMatMul/BatchMatMulV2 node, skip fusion pass.");
        return GRAPH_NOT_CHANGED;
    }

    bool changed = false;
    for (auto& bmmNode : bmmNodeList) {
        auto status = ProcessBatchMatMulNode(graph, bmmNode, passContext);
        if (status == SUCCESS) {
            changed = true;
        } else if (status != GRAPH_NOT_CHANGED) {
            return status;
        }
    }

    OP_LOGD(kPassName, "Exit BatchMatMul2TransposeBatchMatMulFusionPass.");
    return changed ? SUCCESS : GRAPH_NOT_CHANGED;
}

REG_FUSION_PASS(BatchMatMul2TransposeBatchMatMulFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
