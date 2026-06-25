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
 * \file quant_batch_matmul_v4_to_v3_fusion_pass.cc
 * \brief quant_batch_matmul_v4_to_v3_fusion_pass
 *
 */

#include "quant_batch_matmul_v4_to_v3_fusion_pass.h"

#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "anchor_util.h"
#include "error_util.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph_optimizer/fusion_common/fusion_turbo.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "op_log.h"
#include "pattern_fusion_util.h"

namespace fe {
namespace {
static const char *OP_TYPE_QMMV4 = "QuantBatchMatmulV4";
static const char *OP_TYPE_QMMV3 = "QuantBatchMatmulV3";

static const char *NAME_QUANTV4 = "quant_batch_matmul_v4";
static const char *V4_TO_V3_FUSION_NAME = "QuantBatchMatmulV4ToV3";

const std::map<size_t, int64_t> V3_V4_INDEX_MAP {
    {0, 0}, {1, 1}, {2, 4}, {3, 7}, {4, 2}, {5, 3}
};
}  // namespace

vector<FusionPattern *> QuantBatchMatmulV4ToV3FusionPass::DefinePatterns()
{
    vector<FusionPattern *> patterns;
    FusionPattern *pattern0 = new (std::nothrow) FusionPattern("QuantBatchMatmulV4ToV3");
    FUSION_PASS_CHECK(pattern0 == nullptr, OP_LOGW(V4_TO_V3_FUSION_NAME, "Failed to new a pattern object."),
                      return patterns);
    pattern0->AddOpDesc(NAME_QUANTV4, {OP_TYPE_QMMV4}).SetOutput(NAME_QUANTV4);
    patterns.push_back(pattern0);
    return patterns;
}

bool QuantBatchMatmulV4ToV3FusionPass::CheckNode(Mapping &mapping) const
{
    ge::NodePtr nodeQuantBmmV4 = GetNodeFromMapping(NAME_QUANTV4, mapping);
    FUSION_PASS_CHECK(nodeQuantBmmV4 == nullptr, OP_LOGW(V4_TO_V3_FUSION_NAME, "QuantBatchMatmulV4 can not be null."),
                      return false);
    const char *nodeName = nodeQuantBmmV4->GetNamePtr();
    ge::GeTensorDescPtr x1Desc = nodeQuantBmmV4->GetOpDesc()->MutableInputDesc(0);
    ge::GeTensorDescPtr x2Desc = nodeQuantBmmV4->GetOpDesc()->MutableInputDesc(1);
    ge::GeTensorDescPtr x1ScaleDesc = nodeQuantBmmV4->GetOpDesc()->MutableInputDesc(3);
    ge::GeTensorDescPtr x2ScaleDesc = nodeQuantBmmV4->GetOpDesc()->MutableInputDesc(4);
    ge::GeTensorDescPtr outputDesc = nodeQuantBmmV4->GetOpDesc()->MutableOutputDesc(0);
    bool isV4Supported = x1Desc->GetDataType() == ge::DT_FLOAT8_E4M3FN &&
                         (x2Desc->GetDataType() == ge::DT_FLOAT4_E2M1 || x2Desc->GetDataType() == ge::DT_FLOAT) &&
                         (outputDesc->GetDataType() == ge::DT_BF16 || outputDesc->GetDataType() == ge::DT_FLOAT16);

    FUSION_PASS_CHECK(
        isV4Supported,
        OP_LOGW(nodeName, "When x1's type is %s, x2's type is %s, y's type is %s, there is no need for graph fusion",
                ge::TypeUtils::DataTypeToSerialString(x1Desc->GetDataType()).c_str(),
                ge::TypeUtils::DataTypeToSerialString(x2Desc->GetDataType()).c_str(),
                ge::TypeUtils::DataTypeToSerialString(outputDesc->GetDataType()).c_str()), return false);
    if (x1ScaleDesc != nullptr && x2ScaleDesc != nullptr) {
        bool isA8W8GBDtype = (x1Desc->GetDataType() == ge::DT_INT8 && x2Desc->GetDataType() == ge::DT_INT8 &&
                        x1ScaleDesc->GetDataType() == ge::DT_FLOAT && x2ScaleDesc->GetDataType() == ge::DT_FLOAT &&
                        outputDesc->GetDataType() == ge::DT_BF16);
        auto x1Shape = x1Desc->GetOriginShape();
        auto x2Shape = x2Desc->GetOriginShape();
        auto x1ScaleShape = x1ScaleDesc->GetOriginShape();
        auto x2ScaleShape = x2ScaleDesc->GetOriginShape();
        bool isA8W8GBDim = x1Shape.GetDimNum() == x1ScaleShape.GetDimNum() && x2Shape.GetDimNum() == x2ScaleShape.GetDimNum();
        FUSION_PASS_CHECK(
            isA8W8GBDtype && isA8W8GBDim,
            OP_LOGW(nodeName, "In G-B quantification, there is no need for graph fusion"), return false);
    }
    return true;
}

size_t QuantBatchMatmulV4ToV3FusionPass::GetV4InputIdx(size_t qmmV3Index) const
{
    size_t qmmV4Index = 0;
    auto iter = V3_V4_INDEX_MAP.find(qmmV3Index);
    if (iter != V3_V4_INDEX_MAP.end()) {
        qmmV4Index = iter->second;
    }
    return qmmV4Index;
}

bool QuantBatchMatmulV4ToV3FusionPass::UpdateMatmulDesc(const ge::NodePtr &v4Node, ge::NodePtr &v3Node) const
{
    ge::OpDescPtr v4Desc = v4Node->GetOpDesc();
    ge::OpDescPtr v3Desc = v3Node->GetOpDesc();
    const char *nodeName = v4Node->GetNamePtr();
    for (size_t idx = 0; idx < v3Desc->GetAllInputsDesc().size(); idx++) {
        OP_LOGD(nodeName, "Update intput %zu desc", GetV4InputIdx(idx));
        if (v4Desc->MutableInputDesc(GetV4InputIdx(idx)) == nullptr) {
            OP_LOGD(nodeName, "The intput %zu desc of node is nullptr.", GetV4InputIdx(idx));
            continue;
        }
        FUSION_PASS_CHECK(v3Desc->UpdateInputDesc(idx, *(v4Desc->MutableInputDesc(GetV4InputIdx(idx)))) != GRAPH_SUCCESS,
                          OP_LOGW(nodeName, "Failed to update QuantBatchMatMulV3 input %zu.", idx), return false);
    }
    FUSION_PASS_CHECK(v4Desc->MutableOutputDesc(0) == nullptr,
                      OP_LOGW(nodeName, "The output desc of node is nullptr."), return false);
    FUSION_PASS_CHECK(v3Desc->UpdateOutputDesc(0, *(v4Desc->MutableOutputDesc(0))) != GRAPH_SUCCESS,
                      OP_LOGW(nodeName, "Failed to update QuantBatchMatMulV3 y."), return false);
    return true;
}

Status QuantBatchMatmulV4ToV3FusionPass::TransferOpTypeV4ToV3(ge::ComputeGraph &graph, const ge::NodePtr &v4Node,
                                                              ge::NodePtr &v3Node) const {
    // init FusionTurbo
    FusionTurbo fusion_util(graph);
    // new a target node and add it into graph
    ge::OpDescPtr v4Desc = v4Node->GetOpDesc();
    const char *nodeName = v4Node->GetNamePtr();
    FUSION_PASS_CHECK(v4Desc == nullptr, OP_LOGW(nodeName, "%s node's OpDesc is null.", OP_TYPE_QMMV4), return FAILED);

    auto fusionNodeDesc = fusion_util.CreateOpDesc(v4Desc->GetName() + "_to_v3", OP_TYPE_QMMV3, 0);
    std::vector<NodePtr> oriNodes = {v4Node};
    std::vector<OpDescPtr> fusionOps = {fusionNodeDesc};
    auto fusionNodeList = graph.FuseNodeKeepTopo(oriNodes, fusionOps);
    FUSION_PASS_CHECK(fusionNodeList.empty(),
                      OP_LOGW(nodeName, "%s fusionNodeList is empty, fusion failed.", OP_TYPE_QMMV3),
                      return PARAM_INVALID);
    v3Node = fusionNodeList[0];
    FUSION_PASS_CHECK(v3Node == nullptr, OP_LOGE(nodeName, "Failed to create node %s.", OP_TYPE_QMMV3),
                        return FAILED);
    ge::OpDescPtr v3Desc = v3Node->GetOpDesc();
    FUSION_PASS_CHECK(v3Desc == nullptr, OP_LOGW(nodeName, "New %s node's OpDesc is null.", OP_TYPE_QMMV3),
                      return FAILED);
    // convert attrs
    for (const auto &attrIter : v4Desc->GetAllAttrs()) {
        FUSION_PASS_CHECK(v3Desc->SetAttr(attrIter.first, attrIter.second) != ge::GRAPH_SUCCESS,
                          OP_LOGE(nodeName, "Set attr[%s] from quant_batch_matmul_v4 to quant_batch_matmul_v3 failed",
                          attrIter.first.c_str()),
                          return FAILED);
    }

    // set input relations, format is {new_node_input_index, {old_node, input_index, peer_output}}
    Relations input_relations;
    for (size_t idx = 0; idx < v3Desc->GetAllInputsSize(); ++idx) {
        input_relations.Add(idx, {v4Node, static_cast<int32_t>(GetV4InputIdx(idx)), PEER});
    }

    Relations output_relations = {{0, {v4Node, 0, PEER}}};

    // transform control links and delete old nodes
    return fusion_util.MultiInOne(v3Node, input_relations, output_relations, {v4Node});
}

Status QuantBatchMatmulV4ToV3FusionPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping,
                                                vector<ge::NodePtr> &fusion_nodes)
{
    OP_LOGD(V4_TO_V3_FUSION_NAME, "The nodes is match to the pattern, begin fusing");
    ge::NodePtr nodeQuantBmmV4 = GetNodeFromMapping(NAME_QUANTV4, mapping);
    const char *nodeName = nodeQuantBmmV4->GetNamePtr();
    FUSION_PASS_CHECK(!CheckNode(mapping), OP_LOGW(nodeName, "No match fusion pass limit."),
                      return NOT_CHANGED);
    ge::NodePtr v3Node = nullptr;
    FUSION_PASS_CHECK(TransferOpTypeV4ToV3(graph, nodeQuantBmmV4, v3Node) != SUCCESS,
                      OP_LOGE(nodeName, "Failed to change op type to quantBatchMatmulV3."), return FAILED);
    FUSION_PASS_CHECK(!UpdateMatmulDesc(nodeQuantBmmV4, v3Node),
                      OP_LOGE(nodeName, "Failed to update quantBatchMatmulV3 desc."),
                      return FAILED);
    fusion_nodes.push_back(v3Node);
    return SUCCESS;
}

REG_PASS("QuantBatchMatmulV4ToV3FusionPass", BUILT_IN_GRAPH_PASS, QuantBatchMatmulV4ToV3FusionPass, FORBIDDEN_CLOSE);
}  // namespace fe