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
 * \file quant_batch_matmul_v4_to_v3_fusion_pass.cpp
 * \brief quant_batch_matmul_v4_to_v3_fusion_pass
 *
 */

#include "quant_batch_matmul_v4_to_v3_fusion_pass.h"

#include <string>
#include <vector>

#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "op_log.h"
#include "es_all_ops.h"

namespace ge {
namespace {
static const char *OP_TYPE_QMMV4 = "QuantBatchMatmulV4";
static const char *OP_TYPE_QMMV3 = "QuantBatchMatmulV3";
static const char *V4_TO_V3_FUSION_NAME = "QuantBatchMatmulV4ToV3";
}

const std::map<size_t, size_t> QuantBatchMatmulV4ToV3FusionPass::V3_V4_INDEX_V4_TO_V3_MAP = {
    {0, 0}, {1, 1}, {2, 4}, {3, 7}, {4, 2}, {5, 3}
};

QuantBatchMatmulV4ToV3FusionPass::QuantBatchMatmulV4ToV3FusionPass() : PatternFusionPass() {}

size_t QuantBatchMatmulV4ToV3FusionPass::GetV4InputIdx(size_t qmmV3Index) const {
  auto iter = V3_V4_INDEX_V4_TO_V3_MAP.find(qmmV3Index);
  if (iter != V3_V4_INDEX_V4_TO_V3_MAP.end()) {
    return iter->second;
  }
  return 0;
}

std::vector<PatternUniqPtr> QuantBatchMatmulV4ToV3FusionPass::Patterns() {
  std::vector<PatternUniqPtr> patterns;

  auto graph_builder = es::EsGraphBuilder("QuantBatchMatmulV4ToV3");
  auto qmmv4 = graph_builder.CreateInput(0);
  auto graph = graph_builder.BuildAndReset({qmmv4});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));
  patterns.emplace_back(std::move(pattern));

  return patterns;
}

bool QuantBatchMatmulV4ToV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult> &match_result) {
  OP_LOGD(V4_TO_V3_FUSION_NAME, "Check node for QuantBatchMatmulV4ToV3 fusion");

  NodeIo v4_output;
  if (match_result->GetCapturedTensor(0, v4_output) != GRAPH_SUCCESS) {
    OP_LOGW(V4_TO_V3_FUSION_NAME, "Failed to get captured tensor");
    return false;
  }

  auto op_desc = v4_output.node.GetOpDesc();
  FUSION_PASS_CHECK(op_desc == nullptr, OP_LOGW(V4_TO_V3_FUSION_NAME, "OpDesc is null."), return false);

  auto x1_desc = op_desc->MutableInputDesc(0);
  auto x2_desc = op_desc->MutableInputDesc(1);
  auto x1_scale_desc = op_desc->MutableInputDesc(3);
  auto x2_scale_desc = op_desc->MutableInputDesc(4);
  auto output_desc = op_desc->MutableOutputDesc(0);

  bool is_v4_supported = x1_desc->GetDataType() == ge::DT_FLOAT8_E4M3FN &&
                          (x2_desc->GetDataType() == ge::DT_FLOAT4_E2M1 || x2_desc->GetDataType() == ge::DT_FLOAT) &&
                          (output_desc->GetDataType() == ge::DT_BF16 || output_desc->GetDataType() == ge::DT_FLOAT16);

  FUSION_PASS_CHECK(
      is_v4_supported,
      OP_LOGW(V4_TO_V3_FUSION_NAME, "When x1's type is %s, x2's type is %s, y's type is %s, there is no need for graph fusion",
              ge::TypeUtils::DataTypeToSerialString(x1_desc->GetDataType()).c_str(),
              ge::TypeUtils::DataTypeToSerialString(x2_desc->GetDataType()).c_str(),
              ge::TypeUtils::DataTypeToSerialString(output_desc->GetDataType()).c_str()),
      return false);

  if (x1_scale_desc != nullptr && x2_scale_desc != nullptr) {
    bool is_a8w8_gbdtype = (x1_desc->GetDataType() == ge::DT_INT8 && x2_desc->GetDataType() == ge::DT_INT8 &&
                             x1_scale_desc->GetDataType() == ge::DT_FLOAT && x2_scale_desc->GetDataType() == ge::DT_FLOAT &&
                             output_desc->GetDataType() == ge::DT_BF16);
    auto x1_shape = x1_desc->GetOriginShape();
    auto x2_shape = x2_desc->GetOriginShape();
    auto x1_scale_shape = x1_scale_desc->GetOriginShape();
    auto x2_scale_shape = x2_scale_desc->GetOriginShape();
    bool is_a8w8_gbdim = x1_shape.GetDimNum() == x1_scale_shape.GetDimNum() &&
                         x2_shape.GetDimNum() == x2_scale_shape.GetDimNum();
    FUSION_PASS_CHECK(
        is_a8w8_gbdtype && is_a8w8_gbdim,
        OP_LOGW(V4_TO_V3_FUSION_NAME, "In G-B quantification, there is no need for graph fusion"),
        return false);
  }

  return true;
}

GraphUniqPtr QuantBatchMatmulV4ToV3FusionPass::Replacement(const std::unique_ptr<MatchResult> &match_result) {
  OP_LOGD(V4_TO_V3_FUSION_NAME, "Create replacement for QuantBatchMatmulV4ToV3 fusion");

  NodeIo v4_output;
  if (match_result->GetCapturedTensor(0, v4_output) != GRAPH_SUCCESS) {
    OP_LOGW(V4_TO_V3_FUSION_NAME, "Failed to get captured tensor");
    return nullptr;
  }

  auto op_desc = v4_output.node.GetOpDesc();
  FUSION_PASS_CHECK(op_desc == nullptr, OP_LOGW(V4_TO_V3_FUSION_NAME, "OpDesc is null."), return nullptr);

  auto graph_builder = es::EsGraphBuilder("QuantBatchMatmulV4ToV3");

  auto v4_inputs = v4_output.node.GetAllInDataAnchors();
  FUSION_PASS_CHECK(v4_inputs.size() < 8, OP_LOGW(V4_TO_V3_FUSION_NAME, "Input size is less than 8."), return nullptr);

  std::vector<es::EsTensorGraphOutput> v3_inputs;
  for (size_t idx = 0; idx < 6; ++idx) {
    size_t v4_idx = GetV4InputIdx(idx);
    if (v4_idx < v4_inputs.size()) {
      auto input_tensor = graph_builder.CreateInput(v4_idx);
      v3_inputs.push_back(input_tensor);
    } else {
      OP_LOGW(V4_TO_V3_FUSION_NAME, "V4 input index %zu is out of range", v4_idx);
      return nullptr;
    }
  }

  auto qmmv3 = es::QuantBatchMatmulV3(v3_inputs[0], v3_inputs[1], v3_inputs[2], v3_inputs[3], v3_inputs[4], v3_inputs[5]);

  auto graph = graph_builder.BuildAndReset({qmmv3});
  FUSION_PASS_CHECK(graph == nullptr, OP_LOGW(V4_TO_V3_FUSION_NAME, "Failed to build replacement graph."), return nullptr);

  auto v3_node = graph->FindFirstNodeMatchType(OP_TYPE_QMMV3);
  FUSION_PASS_CHECK(v3_node == nullptr, OP_LOGW(V4_TO_V3_FUSION_NAME, "Failed to find QuantBatchMatmulV3 node."), return nullptr);

  for (const auto &attr_iter : op_desc->GetAllAttrs()) {
    FUSION_PASS_CHECK(v3_node->GetOpDesc()->SetAttr(attr_iter.first, attr_iter.second) != ge::GRAPH_SUCCESS,
                      OP_LOGE(V4_TO_V3_FUSION_NAME, "Set attr[%s] from QuantBatchMatmulV4 to QuantBatchMatmulV3 failed",
                              attr_iter.first.c_str()),
                      return nullptr);
  }

  return graph;
}

REG_FUSION_PASS(QuantBatchMatmulV4ToV3FusionPass).Stage(CustomPassStage::kBeforeInferShape);
}
