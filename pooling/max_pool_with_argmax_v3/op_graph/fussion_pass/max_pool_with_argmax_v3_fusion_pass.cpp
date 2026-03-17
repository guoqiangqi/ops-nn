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
#include "max_pool_with_argmax_v3_fusion_pass.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
const std::string kPassName = "MaxPoolWithArgmaxV3FusionPass";
const int64_t kMaxPoolWithArgmaxCaptureIdx = 0l;

PatternUniqPtr MakePatternForMaxPoolWithArgmax(const std::string& op_type)
{
    std::string pattern_name = "PatternFor" + op_type;
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());
    auto x = graph_builder.CreateInput();
    auto [y, argmax] = es::MaxPoolWithArgmax(x);
    auto graph = graph_builder.BuildAndReset({y, argmax});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*y.GetProducer(), 0});
    return pattern;
}

bool IsTargetPlatform()
{
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, kPassName.c_str.c_str(), "Get platform_info failed.");
    const std::string soc = platform_info.str_info.short_soc_version;
    bool is_regbase = (soc == "Ascend910B") || (soc == "Ascend910_93") || (soc == "Ascend950");
    OPS_LOG_D(kPassName.c_str(), "Platform short: %s", soc.c_str());
    if (!is_regbase) {
        OPS_LOG_D(kPassName.c_str(), "Platform is not support, only work on Ascend910B/Ascend910_93/Ascend950.");
        return false;
    }
    return true;
}

bool CheckDtype(const std::unique_ptr<MatchResult>& match_result)
{
    NodeIo maxpool_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kMaxPoolWithArgmaxCaptureIdx, maxpool_node) != SUCCESS, false,
        kPassName.c_str(), "get MaxPoolWithArgmax node failed.");
    TensorDesc input_desc;
    maxpool_node.node.GetInputDesc(0, input_desc);
    DataType input_dtype = input_desc.GetDataType();
    bool is_supported_dtype = (input_dtype == DT_FLOAT) || (input_dtype == DT_FLOAT16) || (input_dtype == DT_BF16);
    if (!is_supported_dtype) {
        OPS_LOG_D(
            kPassName.c_str(), "Only support DT_FLOAT/DT_FLOAT16/DT_BF16, but now input_dtype is %d", input_dtype);
        return false;
    }
    return true;
}

} // namespace

std::vector<PatternUniqPtr> MaxPoolWithArgmaxV3FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> pattern_graphs;
    pattern_graphs.emplace_back(MakePatternForMaxPoolWithArgmax("MaxPoolWithArgmax"));
    pattern_graphs.emplace_back(MakePatternForMaxPoolWithArgmax("MaxPoolWithArgmaxV1"));
    pattern_graphs.emplace_back(MakePatternForMaxPoolWithArgmax("MaxPoolWithArgmaxV2"));
    return pattern_graphs;
}

bool MaxPoolWithArgmaxV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for MaxPoolWithArgmaxV3FusionPass");

    if (!IsTargetPlatform()) {
        OPS_LOG_D(kPassName.c_str(), "Check platform fail");
        return false;
    }
    if (!CheckDtype(match_result)) {
        OPS_LOG_D(kPassName.c_str(), "Check dtype fail");
        return false;
    }
    return true;
}

GraphUniqPtr MaxPoolWithArgmaxV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for MaxPoolWithArgmaxV3FusionPass");
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
        input_dtypes.emplace_back(tensor_desc.GetDataType());
        input_formats.emplace_back(tensor_desc.GetFormat());
    }

    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto r_x = replace_graph_builder.CreateInput(0, "x", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());

    NodeIo maxpool_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kMaxPoolWithArgmaxCaptureIdx, maxpool_node) != SUCCESS, nullptr,
        kPassName.c_str(), "get MaxPoolWithArgmax node failed.");

    AscendString node_type;
    maxpool_node.node.GetType(node_type);
    std::string node_type_str = node_type.GetString();

    Operator op = ge::OpDescUtils::CreateOperatorFromNode(maxpool_node.node);

    const size_t DIM_SIZE4 = 4;
    std::vector<int64_t> ksize_list;
    if (op.GetAttr("ksize", ksize_list) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "GetAttr ksize failed!");
        return nullptr;
    }
    if (ksize_list.size() != DIM_SIZE4) {
        OPS_LOG_E(kPassName.c_str(), "length of ksize must be equal to 4!");
        return nullptr;
    }

    std::vector<int64_t> strides_list;
    if (op.GetAttr("strides", strides_list) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "GetAttr strides failed!");
        return nullptr;
    }
    if (strides_list.size() != DIM_SIZE4) {
        OPS_LOG_E(kPassName.c_str(), "length of strides must be equal to 4!");
        return nullptr;
    }

    std::vector<int64_t> dilation_list;
    if (op.GetAttr("dilation", dilation_list) == ge::GRAPH_SUCCESS) {
        if (dilation_list.size() != DIM_SIZE4) {
            OPS_LOG_E(kPassName.c_str(), "length of dilation must be equal to 4!");
            return nullptr;
        }
    } else {
        dilation_list = {1, 1, 1, 1};
    }

    std::vector<int64_t> pads_list;
    std::string padding_mode;
    bool is_v0 = (node_type_str == "MaxPoolWithArgmax");
    bool is_v2 = (node_type_str == "MaxPoolWithArgmaxV2");

    if (is_v0) {
        if (op.GetAttr("padding", padding_mode) != ge::GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "GetAttr padding failed!");
            return nullptr;
        }
    } else {
        if (op.GetAttr("pads", pads_list) != ge::GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "GetAttr pads failed!");
            return nullptr;
        }
        if (pads_list.size() != DIM_SIZE4) {
            OPS_LOG_E(kPassName.c_str(), "length of pads must be equal to 4!");
            return nullptr;
        }
    }

    Format input_format = input_formats[0];
    std::string data_format = (input_format == FORMAT_NHWC) ? "NHWC" : "NCHW";

    bool ceil_mode = false;
    op.GetAttr("ceil_mode", ceil_mode);

    std::vector<int64_t> ksize_2d;
    std::vector<int64_t> strides_2d;
    std::vector<int64_t> dilation_2d;
    std::vector<int64_t> pads_2d;

    if ((input_format == FORMAT_NCHW) && is_v2) {
        ksize_2d = {ksize_list[2], ksize_list[3]};
        strides_2d = {strides_list[2], strides_list[3]};
        dilation_2d = {dilation_list[2], dilation_list[3]};
        pads_2d = {pads_list[2], pads_list[3]};
    } else {
        ksize_2d = {ksize_list[1], ksize_list[2]};
        strides_2d = {strides_list[1], strides_list[2]};
        dilation_2d = {dilation_list[1], dilation_list[2]};
        pads_2d = {pads_list[1], pads_list[2]};
    }

    auto [y, argmax] =
        es::MaxPoolWithArgmaxV3(r_x, ksize_2d, strides_2d, pads_2d, dilation_2d, 3, ceil_mode, data_format);

    GNode maxpoolv3_node = *y.GetProducer();
    TensorDesc argmax_desc;
    maxpoolv3_node.GetOutputDesc(1, argmax_desc);
    argmax_desc.SetDataType(DT_INT32);
    maxpoolv3_node.UpdateOutputDesc(1, argmax_desc);

    GraphUniqPtr replaceGraph = replace_graph_builder.BuildAndReset({{y, argmax}});

    std::vector<Shape> infer_input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        infer_input_shapes.emplace_back(tensor_desc.GetShape());
    }
    if (GeUtils::InferShape(*replaceGraph, infer_input_shapes) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }

    return std::move(replaceGraph);
}

REG_FUSION_PASS(MaxPoolWithArgmaxV3FusionPass).Stage(CustomPassStage::kAfterInferShape);
} // namespace ops
