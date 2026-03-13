/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file quant_batch_matmul_v4_transpose_fusion_pass.cc
 * \brief quant_batch_matmul_v4_transpose_fusion_pass
 *
 */

/*!
 * @brief: parse nodes matched in mapping and call graph DoFusion. fusion rule like this:
 *
 * 
 *                     x2          x2_scale
 *                      |             /
 *            x1     transpose    transpose                    x1          x2     x2_scale 
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |  
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 *
 *                      x2          x2_scale
 *                      |             /
 *            x1     transpose      reshape                       x1          x2     x2_scale 
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |  
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out 
 * 
 *                                    x2_scale
 *                                    |    \
 *                                    |     \                        
 *                                    |     shape
 *                                    |       /
 *                                    |    gather
 *                                    |     /
 *                      x2            |   pack
 *                      |             |   /
 *            x1     transpose      reshape                       x1          x2     x2_scale 
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |  
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out                 
 *
 */

#include "quant_batch_matmul_v4_transpose_fusion_pass.h"

#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "anchor_util.h"
#include "error_util.h"
#include "fp16_t.hpp"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph_optimizer/fusion_common/fusion_turbo.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "op_log.h"
#include "pattern_fusion_util.h"
#include "platform/platform_info.h"

namespace fe {
namespace {
// optype of node in quant_batchmatmul_transpose
static const char *OP_TYPE_TRANSPOSE = "Transpose";
static const char *OP_TYPE_TRANSPOSED = "TransposeD";
static const char *OP_TYPE_QUANTBMMV4 = "QuantBatchMatmulV4";
static const char *OP_TYPE_RESHAPE = "Reshape";
static const char *OP_TYPE_PACK = "Pack";
static const char *OP_TYPE_GATHER = "Gather";
static const char *OP_TYPE_SHAPE = "Shape";
// name in quant_batchmatmul_transpose
static const char *NAME_TRANSPOSE = "transpose";
static const char *NAME_QUANTBMMV4 = "quant_batch_matmul_v4";
static const char *kFusedOpType = "QuantBatchMatmulV4TransposeFusionPass";

static const int SHAPE_LEN = 2;
static const int X1_INDEX = 0;
static const int X2_INDEX = 1;
static const int X1_SCALE_INDEX = 3;
static const int X2_SCALE_INDEX = 4;
}  // namespace

vector<FusionPattern *> QuantBatchMatmulV4TransposeFusionPass::DefinePatterns()
{
    vector<FusionPattern *> patterns;

    FusionPattern *pattern0 = new (std::nothrow) FusionPattern("QuantBatchMatmulV4Transpose");
    FUSION_PASS_CHECK(pattern0 == nullptr, OP_LOGW(NAME_QUANTBMMV4, "Failed to new a pattern object."),
                      return patterns);
    pattern0->AddOpDesc(NAME_TRANSPOSE, {OP_TYPE_TRANSPOSE, OP_TYPE_TRANSPOSED})
        .AddOpDesc(NAME_QUANTBMMV4, {OP_TYPE_QUANTBMMV4})
        .SetInputs(NAME_QUANTBMMV4, {NAME_TRANSPOSE})
        .SetOutput(NAME_QUANTBMMV4);
    patterns.push_back(pattern0);

    return patterns;
}

bool QuantBatchMatmulV4TransposeFusionPass::RelinkNode(ge::NodePtr &nodeQuantBmmv4, ge::NodePtr &nodeTrans,
                                                       const int index)
{
    if (nodeTrans != nullptr) {
        ge::OutDataAnchorPtr preAnchorPtr = GetPeerOutAnchorWithInDataAnchor(nodeTrans, 0);
        ge::InDataAnchorPtr postAnchorPtr = nodeQuantBmmv4->GetInDataAnchor(index);
        FUSION_PASS_CHECK(GraphUtils::RemoveEdge(nodeTrans->GetOutAnchor(0), postAnchorPtr) != GRAPH_SUCCESS,
                          OP_LOGW(kFusedOpType, "failed to remove edge between transpose and quant_bmm_v4"),
                          return false);
        FUSION_PASS_CHECK(GraphUtils::AddEdge(preAnchorPtr, postAnchorPtr) != GRAPH_SUCCESS,
                          OP_LOGW(kFusedOpType, "failed to add edge between input and quant_bmm_v4"), return false);
    }
    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::RelinkGraph(ge::NodePtr &nodeQuantBmmv4, ge::NodePtr &nodeTransX2,
                                                        ge::NodePtr &nodeTransX2Scale)
{
    FUSION_PASS_CHECK(!RelinkNode(nodeQuantBmmv4, nodeTransX2, X2_INDEX), OP_LOGW(kFusedOpType, "failed to relink x2"),
                      return false);
    FUSION_PASS_CHECK(!RelinkNode(nodeQuantBmmv4, nodeTransX2Scale, X2_SCALE_INDEX),
                      OP_LOGW(kFusedOpType, "failed to relink x2_scale"), return false);

    if (node_reshape_x2_scale != nullptr) {
        FUSION_PASS_CHECK(
            !RelinkNode(nodeQuantBmmv4, node_reshape_x2_scale, X2_SCALE_INDEX),
            OP_LOGW(kFusedOpType, "failed to relink x2_scale"), return false);

        if (isDynamic) {
            std::vector<int32_t> input_idx = {0};
            std::vector<int32_t> reshape_input_idx = {1};
            FUSION_PASS_CHECK(
                FusionTurbo::BreakInput(node_reshape_x2_scale, reshape_input_idx) != GRAPH_SUCCESS,
                OP_LOGW(kFusedOpType, "failed to remove edge between reshape and pack"), return false);
            if (node_pack_x2_scale != nullptr) {
                FUSION_PASS_CHECK(
                    FusionTurbo::BreakInput(node_pack_x2_scale, input_idx) != GRAPH_SUCCESS,
                    OP_LOGW(kFusedOpType, "failed to remove edge between reshape and pack"), return false);
            }
            if (node_gather_x2_scale != nullptr) {
                FUSION_PASS_CHECK(
                    FusionTurbo::BreakInput(node_gather_x2_scale, input_idx) != GRAPH_SUCCESS,
                    OP_LOGW(kFusedOpType, "failed to remove edge between pack and gather"), return false);
            }
            if (node_shape_x2_scale != nullptr) {
                FUSION_PASS_CHECK(
                    FusionTurbo::BreakInput(node_shape_x2_scale, input_idx) != GRAPH_SUCCESS,
                    OP_LOGW(kFusedOpType, "failed to remove edge between gather and shape"), return false);
            }
        }
    }

    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::UpdateDesc(ge::NodePtr &nodeQuantBmmv4, ge::NodePtr &nodeTransX2,
                                                       ge::NodePtr &nodeTransX2Scale)
{
    if (nodeTransX2 != nullptr) {
        FUSION_PASS_CHECK(
            nodeTransX2->GetOpDesc() == nullptr,
            OP_LOGW(kFusedOpType, "the transpose node's op desc is null"), return false);        
        FUSION_PASS_CHECK(nodeQuantBmmv4->GetOpDesc()->UpdateInputDesc(
                              "x2", nodeTransX2->GetOpDesc()->GetInputDesc(0)) != GRAPH_SUCCESS,
                          OP_LOGW(kFusedOpType, "update the desc of input x2 failed"), return false);
    }
    if (nodeTransX2Scale != nullptr) {
        FUSION_PASS_CHECK(
            nodeTransX2Scale->GetOpDesc() == nullptr,
            OP_LOGW(kFusedOpType, "the transpose node's op desc is null"), return false);     
        FUSION_PASS_CHECK(nodeQuantBmmv4->GetOpDesc()->UpdateInputDesc(
                              "x2_scale", nodeTransX2Scale->GetOpDesc()->GetInputDesc(0)) != GRAPH_SUCCESS,
                          OP_LOGW(kFusedOpType, "update the desc of input x2_scale failed"), return false);
    }

    if (node_reshape_x2_scale != nullptr) {
        FUSION_PASS_CHECK(
            node_reshape_x2_scale->GetOpDesc() == nullptr,
            OP_LOGW(kFusedOpType, "the reshape node's op desc is null"), return false);     
        FUSION_PASS_CHECK(nodeQuantBmmv4->GetOpDesc()->UpdateInputDesc(
                              "x2_scale", node_reshape_x2_scale->GetOpDesc()->GetInputDesc(0)) != GRAPH_SUCCESS,
                          OP_LOGW(kFusedOpType, "update the op desc of input x2_scale failed"), return false);
    }
    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::RemoveNode(ge::ComputeGraph &graph, ge::NodePtr &nodeTransX2,
                                                       ge::NodePtr &nodeTransX2Scale)
{
    if (nodeTransX2 != nullptr) {
        FUSION_PASS_CHECK(graph.RemoveNode(nodeTransX2) != GRAPH_SUCCESS,
                          OP_LOGW(kFusedOpType, "failed to remove the transpose_x2."), return false);
    }
    if (nodeTransX2Scale != nullptr) {
        FUSION_PASS_CHECK(graph.RemoveNode(nodeTransX2Scale) != GRAPH_SUCCESS,
                          OP_LOGW(kFusedOpType, "failed to remove the nodeTransX2Scale."), return false);
    }

    if (node_reshape_x2_scale != nullptr) {
        FUSION_PASS_CHECK(
            graph.RemoveNode(node_reshape_x2_scale) != GRAPH_SUCCESS,
            OP_LOGW(kFusedOpType, "failed to remove the reshape node."), return false);
        if (isDynamic) {
            if (node_pack_x2_scale != nullptr) {
                FUSION_PASS_CHECK(
                    graph.RemoveNode(node_pack_x2_scale) != GRAPH_SUCCESS,
                    OP_LOGW(kFusedOpType, "failed to remove the pack node."), return false);
            }
            if (node_gather_x2_scale != nullptr) {
                FUSION_PASS_CHECK(
                    graph.RemoveNode(node_gather_x2_scale) != GRAPH_SUCCESS,
                    OP_LOGW(kFusedOpType, "failed to remove the gather node."), return false);
            }
            if (node_shape_x2_scale != nullptr) {
                FUSION_PASS_CHECK(
                    graph.RemoveNode(node_shape_x2_scale) != GRAPH_SUCCESS,
                    OP_LOGW(kFusedOpType, "failed to remove the shape node."), return false);
            }
        }
    }
    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckReshapeTranspose(const ge::NodePtr& nodeX2ScaleReshape) const
{
    ge::NodePtr x2ScaleData = FusionTurbo::GetPeerOutNode(nodeX2ScaleReshape, 0);
    FUSION_PASS_CHECK(
        x2ScaleData == nullptr, OP_LOGW(kFusedOpType, "the node of x2Scale is null"), return false);
    auto x2ScaleDataInputDesc = GetCurrNodeMutableInputDesc(x2ScaleData, 0);
    FUSION_PASS_CHECK(
        x2ScaleDataInputDesc == nullptr,
        CUBE_INNER_ERR_REPORT(kFusedOpType, "the intput desc of x2Scale node is null."), return false);

    vector<int64_t> inputShape = x2ScaleDataInputDesc->GetShape().GetDims();
    // Reshape节点输入shape为2维且其中含有1，则Reshape和Transpose操作等价，按原有图融合逻辑消除Reshape节点
    if (inputShape.size() == 2 && (inputShape[0] == 1 || inputShape[1] == 1)) {
        return true;
    }

    return false;
}

bool QuantBatchMatmulV4TransposeFusionPass::GetScaleTransNode(ge::NodePtr &nodeQuantBmmv4,
                                                              ge::NodePtr &nodeTransX2Scale)
{
    ge::NodePtr nodeX2Scale = GetPeerOutNodeWithInDataAnchor(nodeQuantBmmv4, X2_SCALE_INDEX);
    FUSION_PASS_CHECK(
        nodeX2Scale == nullptr, OP_LOGW(kFusedOpType, "the input node X2Scale of nodeQuantBmmv4 is null"),
        return false);
    if (nodeX2Scale->GetType() == OP_TYPE_TRANSPOSE || nodeX2Scale->GetType() == OP_TYPE_TRANSPOSED) {
        nodeTransX2Scale = nodeX2Scale;
    } else if (nodeX2Scale->GetType() == OP_TYPE_RESHAPE) {
        FUSION_PASS_CHECK(
            !CheckReshapeTranspose(nodeX2Scale),
            CUBE_INNER_ERR_REPORT(kFusedOpType, "the reshape_scale node is not equivalent with transpose node."),
            return false);
        node_reshape_x2_scale = nodeX2Scale;
        // 区分动静态场景：
        // 静态场景transpose节点会被优化成reshape节点。动态场景transpose节点会被优化成reshpae、pack、gather和shape节点。
        isDynamic = FusionTurbo::IsUnknownShape(node_reshape_x2_scale, 0, true);
        if (isDynamic) {
            node_pack_x2_scale = FusionTurbo::GetPeerOutNode(node_reshape_x2_scale, 1);
            FUSION_PASS_CHECK(
                node_pack_x2_scale == nullptr || node_pack_x2_scale->GetType() != OP_TYPE_PACK,
                OP_LOGW(kFusedOpType, "in dynamic scene, the pack node before reshape node does not exist"),
                return false);

            node_gather_x2_scale = FusionTurbo::GetPeerOutNode(node_pack_x2_scale, 0);
            FUSION_PASS_CHECK(
                node_gather_x2_scale == nullptr || node_gather_x2_scale->GetType() != OP_TYPE_GATHER,
                OP_LOGW(kFusedOpType, "in dynamic scene, the gather node before pack node does not exist"),
                return false);

            node_shape_x2_scale = FusionTurbo::GetPeerOutNode(node_gather_x2_scale, 0);
            FUSION_PASS_CHECK(
                node_shape_x2_scale == nullptr || node_shape_x2_scale->GetType() != OP_TYPE_SHAPE,
                OP_LOGW(kFusedOpType, "in dynamic scene, the shape node before gather node does not exist"),
                return false);

            node_data_x2_scale = FusionTurbo::GetPeerOutNode(node_shape_x2_scale, 0);
            FUSION_PASS_CHECK(
                node_data_x2_scale == nullptr,
                OP_LOGW(kFusedOpType, "in dynamic scene, the x2Scale node before shape node is null"), return false);
        }
    }
    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckNodeDtype(ge::GeTensorDescPtr& x1Desc, ge::GeTensorDescPtr& x2Desc,
                                                           ge::GeTensorDescPtr& outputDesc) const
{
    static const std::vector<ge::DataType> legalX1InputDtypes = {DT_FLOAT8_E4M3FN};
    static const std::vector<ge::DataType> legalX2InputDtypes = {DT_FLOAT4_E2M1, DT_FLOAT};
    static const std::vector<ge::DataType> legalOutDtypes = {DT_BF16};
    FUSION_PASS_CHECK(std::find(legalX1InputDtypes.cbegin(), legalX1InputDtypes.cend(), x1Desc->GetDataType()) ==
                          legalX1InputDtypes.cend(),
                      OP_LOGW(kFusedOpType, "X1 dtype is %s, which must be FLOAT8_E4M3FN",
                              ge::TypeUtils::DataTypeToSerialString(x1Desc->GetDataType()).c_str()),
                      return false);
    FUSION_PASS_CHECK(std::find(legalX2InputDtypes.cbegin(), legalX2InputDtypes.cend(), x2Desc->GetDataType()) ==
                          legalX2InputDtypes.cend(),
                      OP_LOGW(kFusedOpType, "X2 dtype is %s, which must be FLOAT4_E2M1",
                              ge::TypeUtils::DataTypeToSerialString(x2Desc->GetDataType()).c_str()),
                      return false);
    FUSION_PASS_CHECK(
        std::find(legalOutDtypes.cbegin(), legalOutDtypes.cend(), outputDesc->GetDataType()) == legalOutDtypes.cend(),
        OP_LOGW(kFusedOpType, "Out dtype is %s, which must be BFLOAT16",
                ge::TypeUtils::DataTypeToSerialString(outputDesc->GetDataType()).c_str()),
        return false);
    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckNodeShape(ge::GeTensorDescPtr &x1Desc,
                                                           ge::GeTensorDescPtr &x2Desc) const
{
    auto x1Shape = x1Desc->GetOriginShape().GetDims();
    auto x2Shape = x2Desc->GetOriginShape().GetDims();
    FUSION_PASS_CHECK(x1Shape.size() != SHAPE_LEN || x2Shape.size() != SHAPE_LEN,
                      OP_LOGW(kFusedOpType, "input x and weight shape length is %zu and %zu, which should be 2",
                              x1Shape.size(), x2Shape.size()),
                      return false);
    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckTranspose(ge::NodePtr &nodeQuantBmmv4) const
{
    ge::NodePtr nodeX2 = GetPeerOutNodeWithInDataAnchor(nodeQuantBmmv4, X2_INDEX);
    FUSION_PASS_CHECK(nodeX2 == nullptr, OP_LOGW(kFusedOpType, "the input node x2 of nodeQuantBmmv4 is null"),
                      return false);
    FUSION_PASS_CHECK(nodeX2->GetType() != OP_TYPE_TRANSPOSE && nodeX2->GetType() != OP_TYPE_TRANSPOSED,
                      OP_LOGW(kFusedOpType, "there is no transpose node before input x2"), return false);
    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::GetTransposeNode(ge::NodePtr &nodeQuantBmmv4, ge::NodePtr &nodeTransX2)
{   
    ge::NodePtr nodeX2 = GetPeerOutNodeWithInDataAnchor(nodeQuantBmmv4, X2_INDEX);
    FUSION_PASS_CHECK(nodeX2 == nullptr,
                    OP_LOGW(kFusedOpType, "the input node x2 of node_quant_batch_matmul_v4 is null"),
                    return false);
    if (nodeX2->GetType() == OP_TYPE_TRANSPOSE || nodeX2->GetType() == OP_TYPE_TRANSPOSED) {
        nodeTransX2 = nodeX2;
        return true;
    }
    return false;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckNode(const Mapping &mapping) const
{
    FUSION_PASS_CHECK(GetNodeFromMapping(NAME_TRANSPOSE, mapping) == nullptr,
                      OP_LOGW(NAME_QUANTBMMV4, "node transpose can not be null."), return false);
    ge::NodePtr nodeQuantBmmv4 = GetNodeFromMapping(NAME_QUANTBMMV4, mapping);
    FUSION_PASS_CHECK(nodeQuantBmmv4 == nullptr, OP_LOGW(NAME_QUANTBMMV4, "node nodeQuantBmmv4 can not be null."),
                      return false);
    FUSION_PASS_CHECK(nodeQuantBmmv4->GetOpDesc() == nullptr,
                      OP_LOGW(NAME_QUANTBMMV4, "node nodeQuantBmmv4's opdesc can not be null."), return false);
    ge::GeTensorDescPtr x1Desc = nodeQuantBmmv4->GetOpDesc()->MutableInputDesc(X1_INDEX);
    ge::GeTensorDescPtr x2Desc = nodeQuantBmmv4->GetOpDesc()->MutableInputDesc(X2_INDEX);
    ge::GeTensorDescPtr outputDesc = nodeQuantBmmv4->GetOpDesc()->MutableOutputDesc(0);

    FUSION_PASS_CHECK(!CheckNodeDtype(x1Desc, x2Desc, outputDesc),
                      OP_LOGW(kFusedOpType, "input or output dtype can not support fusion"), return false);
    FUSION_PASS_CHECK(!CheckNodeShape(x1Desc, x2Desc),
                      OP_LOGW(kFusedOpType, "input or output shape can not support fusion"), return false);
    FUSION_PASS_CHECK(!CheckTranspose(nodeQuantBmmv4), OP_LOGW(kFusedOpType, "there is not transpose need to fusion pass"),
                      return false);
    return true;
}

Status QuantBatchMatmulV4TransposeFusionPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping,
                                                     vector<ge::NodePtr> & /* fusion_nodes */)
{
    OP_LOGD(NAME_QUANTBMMV4, "The node match to the pattern, begin fusing");
    FUSION_PASS_CHECK_NOLOG(!CheckNode(mapping), return NOT_CHANGED);

    ge::NodePtr nodeQuantBmmv4 = GetNodeFromMapping(NAME_QUANTBMMV4, mapping);
    FUSION_PASS_CHECK(nodeQuantBmmv4 == nullptr, OP_LOGW(NAME_QUANTBMMV4, "node nodeQuantBmmv4 can not be null."),
                      return GRAPH_FAILED);
    ge::NodePtr nodeTransX2 = nullptr;
    ge::NodePtr nodeTransX2Scale = nullptr;
    FUSION_PASS_CHECK(!GetTransposeNode(nodeQuantBmmv4, nodeTransX2),
                      OP_LOGW(kFusedOpType, "get the transpose node failed"), return NOT_CHANGED);

    if (nodeTransX2 != nullptr) {
        FUSION_PASS_CHECK(!GetScaleTransNode(nodeQuantBmmv4, nodeTransX2Scale),
                        OP_LOGW(kFusedOpType, "get the scale node failed"), return NOT_CHANGED);

        // transpose the attr when with the transpose nodes
        bool transpose_x2;
        FUSION_PASS_CHECK(!ge::AttrUtils::GetBool(nodeQuantBmmv4->GetOpDesc(), "transpose_x2", transpose_x2),
                          OP_LOGW(kFusedOpType, "get the attr transpose_x2 failed"), return NOT_CHANGED);
        FUSION_PASS_CHECK(!ge::AttrUtils::SetBool(nodeQuantBmmv4->GetOpDesc(), "transpose_x2", !transpose_x2),
                          OP_LOGW(kFusedOpType, "set the attr transpose_x2 failed"), return NOT_CHANGED);
    }

    FUSION_PASS_CHECK(!RelinkGraph(nodeQuantBmmv4, nodeTransX2, nodeTransX2Scale),
                      OP_LOGE(kFusedOpType, "failed to relink the input nodes with nodeQuantBmmv4"),
                      return GRAPH_FAILED);
    FUSION_PASS_CHECK(!UpdateDesc(nodeQuantBmmv4, nodeTransX2, nodeTransX2Scale),
                      OP_LOGE(kFusedOpType, "failed to update the input desc of nodeQuantBmmv4"), return GRAPH_FAILED);
    FUSION_PASS_CHECK(!RemoveNode(graph, nodeTransX2, nodeTransX2Scale),
                      OP_LOGE(kFusedOpType, "failed to remove transpose node"), return GRAPH_FAILED);
    OP_LOGD(kFusedOpType, "The nodes is match to the pattern, fuse succ");
    return SUCCESS;
}

REG_PASS("QuantBatchMatmulV4TransposeFusionPass", BUILT_IN_GRAPH_PASS,
         QuantBatchMatmulV4TransposeFusionPass, SINGLE_SCENE_OPEN);

}  // namespace fe