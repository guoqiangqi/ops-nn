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
 * \file quant_batch_matmul_v4_transpose_fusion_pass.cpp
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

#include <ge/es_graph_builder.h>
#include <ge/fusion/pattern.h>

#include "es_nn_ops.h"
#include "es_math_ops.h"

#include "graph/common/graph.h"
#include "graph/operator_reg.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "operator_fusion/fusion_pass_register.h"
#include "operator_fusion/pattern_matcher.h"
#include "operator_fusion/pattern_utils.h"
#include "operator_fusion/utils.h"
#include "register/ops_registry.h"
#include "utils/common_util.h"
#include "utils/log_adapter.h"

using namespace ge;

namespace ops {
namespace {
const std::string kPassName = "AddQuantBatchMatmulV4TransposeFusionPass";

static const int SHAPE_LEN = 2;
static const int X1_INDEX = 0;
static const int X2_INDEX = 1;
static const int X1_SCALE_INDEX = 3;
static const int X2_SCALE_INDEX = 4;

constexpr int kQuantBmmv4CaptureIdx = 0;
constexpr int kTransposeCaptureIdx = 1;
constexpr int kX2ScaleCaptureIdx = 2;
constexpr int kReshapeCaptureIdx = 3;
constexpr int kPackCaptureIdx = 4;

bool QuantBatchMatmulV4TransposeFusionPass::CheckNodeDtype(const NodeIo& node) const
{
    TensorDesc x1_desc;
    OP_LOGE_IF(node.node.GetInputDesc(X1_INDEX, x1_desc) != GRAPH_SUCCESS, false,
               QuantBatchMatmulV4TransposeFusionPass, "failed to get x1 input desc");

    TensorDesc x2_desc;
    OP_LOGE_IF(node.node.GetInputDesc(X2_INDEX, x2_desc) != GRAPH_SUCCESS, false,
               QuantBatchMatmulV4TransposeFusionPass, "failed to get x2 input desc");

    TensorDesc output_desc;
    OP_LOGE_IF(node.node.GetOutputDesc(0, output_desc) != GRAPH_SUCCESS, false,
               QuantBatchMatmulV4TransposeFusionPass, "failed to get output desc");

    static const std::vector<ge::DataType> legal_x1_input_dtypes = {DT_FLOAT8_E4M3FN};
    static const std::vector<ge::DataType> legal_x2_input_dtypes = {DT_FLOAT4_E2M1, DT_FLOAT};
    static const std::vector<ge::DataType> legal_out_dtypes = {DT_BF16};

    OP_LOGE_IF(std::find(legal_x1_input_dtypes.cbegin(), legal_x1_input_dtypes.cend(), x1_desc.GetDataType()) ==
                   legal_x1_input_dtypes.cend(),
               false, QuantBatchMatmulV4TransposeFusionPass,
               "X1 dtype is %s, which must be FLOAT8_E4M3FN",
               TypeUtils::DataTypeToSerialString(x1_desc.GetDataType()).c_str());

    OP_LOGE_IF(std::find(legal_x2_input_dtypes.cbegin(), legal_x2_input_dtypes.cend(), x2_desc.GetDataType()) ==
                   legal_x2_input_dtypes.cend(),
               false, QuantBatchMatmulV4TransposeFusionPass,
               "X2 dtype is %s, which must be FLOAT4_E2M1",
               TypeUtils::DataTypeToSerialString(x2_desc.GetDataType()).c_str());

    OP_LOGE_IF(std::find(legal_out_dtypes.cbegin(), legal_out_dtypes.cend(), output_desc.GetDataType()) ==
                   legal_out_dtypes.cend(),
               false, QuantBatchMatmulV4TransposeFusionPass,
               "Out dtype is %s, which must be BFLOAT16",
               TypeUtils::DataTypeToSerialString(output_desc.GetDataType()).c_str());

    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckNodeShape(const NodeIo& node) const
{
    TensorDesc x1_desc;
    OP_LOGE_IF(node.node.GetInputDesc(X1_INDEX, x1_desc) != GRAPH_SUCCESS, false,
               QuantBatchMatmulV4TransposeFusionPass, "failed to get x1 input desc");

    TensorDesc x2_desc;
    OP_LOGE_IF(node.node.GetInputDesc(X2_INDEX, x2_desc) != GRAPH_SUCCESS, false,
               QuantBatchMatmulV4TransposeFusionPass, "failed to get x2 input desc");

    Shape x1_shape = x1_desc.GetOriginShape();
    Shape x2_shape = x2_desc.GetOriginShape();

    OP_LOGE_IF(x1_shape.GetDimNum() != SHAPE_LEN || x2_shape.GetDimNum() != SHAPE_LEN,
               false, QuantBatchMatmulV4TransposeFusionPass,
               "input x and weight shape length is %zu and %zu, which should be 2",
               x1_shape.GetDimNum(), x2_shape.GetDimNum());

    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckReshapeTranspose(const NodeIo& node) const
{
    TensorDesc input_desc;
    OP_LOGE_IF(node.node.GetInputDesc(0, input_desc) != GRAPH_SUCCESS, false,
               QuantBatchMatmulV4TransposeFusionPass, "failed to get reshape input desc");

    Shape input_shape = input_desc.GetShape().GetDims();

    if (input_shape.GetDimNum() == 2 && (input_shape.GetDim(0) == 1 || input_shape.GetDim(1) == 1)) {
        return true;
    }

    return false;
}

} // namespace

std::vector<PatternUniqPtr> QuantBatchMatmulV4TransposeFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> pattern_graphs;

    auto graph_builder = es::EsGraphBuilder("QuantBatchMatmulV4Transpose");
    auto [x1, x2, x1_scale, x2_scale, x1_offset, x2_offset] = graph_builder.CreateInputs<6>();
    auto transpose = es::Transpose(x2);
    auto quant_bmmv4 = es::QuantBatchMatmulV4(x1, transpose, x1_scale, x2_scale, x1_offset, x2_offset);
    auto graph = graph_builder.BuildAndReset({quant_bmmv4});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*transpose.GetProducer(), 0})
        .CaptureTensor({*quant_bmmv4.GetProducer(), 0});

    return pattern_graphs;
}

bool QuantBatchMatmulV4TransposeFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result) const
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for QuantBatchMatmulV4TransposeFusionPass");
    NodeIo quant_bmmv4_node;
    if (match_result->GetCapturedTensor(kQuantBmmv4CaptureIdx, quant_bmmv4_node) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "get quant batch matmul node failed");
        return false;
    }
    if (!CheckNodeDtype(quant_bmmv4_node)) {
        OPS_LOG_D(kPassName.c_str(), "input or output dtype can not support fusion");
        return false;
    }
    if (!CheckNodeShape(quant_bmmv4_node)) {
        OPS_LOG_D(kPassName.c_str(), "input or output shape can not support fusion");
        return false;
    }
    if (!CheckReshapeTranspose(quant_bmmv4_node)) {
        OPS_LOG_D(kPassName.c_str(), "transporse can not support fusion");
        return false;
    }

    return true;
}

std::unique_ptr<Graph> QuantBatchMatmulV4TransposeFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    NodeIo quant_bmmv4_node;
    match_result->GetCapturedTensor(kQuantBmmv4CaptureIdx, quant_bmmv4_node);

    NodeIo transpose_node;
    match_result->GetCapturedTensor(kTransposeCaptureIdx, transpose_node);

    TensorDesc x2_desc;
    OP_LOGE_IF(quant_bmmv4_node.node.GetInputDesc(X2_INDEX, x2_desc) != GRAPH_SUCCESS, nullptr,
               QuantBatchMatmulV4TransposeFusionPass, "failed to get x2 input desc");

    auto replace_builder = es::EsGraphBuilder("QuantBatchMatmulV4TransposeReplacement");

    auto [x1, x2, x1_scale, x2_scale, x1_offset, x2_offset] = replace_builder.CreateInputs<6>();

    bool transpose_x2 = false;
    quant_bmmv4_node.node.GetAttr("transpose_x2", transpose_x2);

    auto new_quant_bmmv4 = es::QuantBatchMatmulV4(x1, x2, x1_scale, x2_scale, x1_offset, x2_offset);
    new_quant_bmmv4.node.SetAttr("transpose_x2", !transpose_x2);

    TensorDesc x1_desc;
    quant_bmmv4_node.node.GetInputDesc(X1_INDEX, x1_desc);
    x1.SetTensorDesc(x1_desc);

    TensorDesc transpose_input_desc;
    transpose_node.node.GetInputDesc(0, transpose_input_desc);
    x2.SetTensorDesc(transpose_input_desc);

    TensorDesc x1_scale_desc;
    quant_bmmv4_node.node.GetInputDesc(X1_SCALE_INDEX, x1_scale_desc);
    x1_scale.SetTensorDesc(x1_scale_desc);

    TensorDesc x2_scale_desc;
    quant_bmmv4_node.node.GetInputDesc(X2_SCALE_INDEX, x2_scale_desc);

    NodeIo x2_scale_node;
    OP_LOGE_IF(match_result->GetCapturedTensor(kX2ScaleCaptureIdx, x2_scale_node) != GRAPH_SUCCESS, nullptr,
               QuantBatchMatmulV4TransposeFusionPass, "failed to get x2_scale captured tensor");

    TensorDesc x2_scale_input_desc;
    x2_scale_node.node.GetInputDesc(0, x2_scale_input_desc);
    x2_scale.SetTensorDesc(x2_scale_input_desc);

    TensorDesc x1_offset_desc;
    quant_bmmv4_node.node.GetInputDesc(5, x1_offset_desc);
    x1_offset.SetTensorDesc(x1_offset_desc);

    TensorDesc x2_offset_desc;
    quant_bmmv4_node.node.GetInputDesc(6, x2_offset_desc);
    x2_offset.SetTensorDesc(x2_offset_desc);

    TensorDesc output_desc;
    quant_bmmv4_node.node.GetOutputDesc(0, output_desc);
    new_quant_bmmv4.SetTensorDesc(output_desc);

    auto graph = replace_builder.BuildAndReset({new_quant_bmmv4});

    OP_LOGE_IF(graph->InferShape() != GRAPH_SUCCESS, nullptr, QuantBatchMatmulV4TransposeFusionPass,
               "failed to infer shape for replacement graph");

    return graph;
}

REG_FUSION_PASS(QuantBatchMatmulV4TransposeFusionPass)
    .Stage(CustomPassStage::kAfterInferShape);

}  // namespace ops
