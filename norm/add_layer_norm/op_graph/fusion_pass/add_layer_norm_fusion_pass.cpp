/**
* This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "common/inc/error_util.h"
#include "add_layer_norm_fusion_pass.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "add_layer_norm_utils.h"

// 在第二个场景中MATCH_RESULT的输出个数
static constexpr int MATCH_RESULT_OUTPUTS_NUM_IN_SITUATION2 = 4;
using namespace ge;
using namespace fe;
using namespace fusion;

/**
 * @brief Define fusion AddLayerNorm pattern (with bias)
 * @details Only support 910_93 and Ascend950
*              Add                                               Add
 *              |                                                 |
 *             Add                                               Add
 *              |                                                 |
 *             Cast      ==>    AddLayerNorm(with bias)          Cast    ====>  AddLayerNorm(with bias)
 *              |                                               /    \                   |
 *           LayerNorm                                     LayerNorm  op               cast
 *              |                                              |                         |
 *            Cast                                             Cast                     op
 *            场景一                                                          场景二
 */
namespace ops {
namespace {
const string kPassName = "AddLayerNormFusionPass";
const int64_t kLayerNormCaptureIdx = 0l;
const int64_t kAdd1CaptureIdx = 1l;
const int64_t kAdd2CaptureIdx = 2l;
const int64_t kCast1CaptureIdx = 3l;

PatternUniqPtr MakePatternForLayernorm(bool make_cast1_as_output){
    string pattern_name = make_cast1_as_output ? "PatternForLayernormS2" : "PatternForLayernormS1";
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());
    auto [x1,x2,gamma,beta,bias] = graph_builder.CreateInputs<5>();
    auto add1 = x2 + bias;
    auto add2 = x1 + add1;
    auto cast1 = es::Cast(add2, DT_FLOAT);
    auto [y, mean, variance] = es::LayerNorm(cast1, gamma, beta);
    y = es::Cast(y, DT_FLOAT16);
    auto graph = make_cast1_as_output ?
            graph_builder.BuildAndReset({y, mean, variance, cast1}) : graph_builder.BuildAndReset({y, mean, variance});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*mean.GetProducer(),0})
            .CaptureTensor({*add1.GetProducer(),0})
            .CaptureTensor({*add2.GetProducer(),0})
            .CaptureTensor({*cast1.GetProducer(),0});
    return pattern;
}

PatternUniqPtr MakePatternForLayernormV3(bool make_cast1_as_output){
    string pattern_name = make_cast1_as_output ? "PatternForLayernormV3S2" : "PatternForLayernormV3S1";
    auto graph_builder = es::EsGraphBuilder(pattern_name.c_str());
    auto [x1,x2,gamma,beta,bias] = graph_builder.CreateInputs<5>();
    auto add1 = x2 + bias;
    auto add2 = x1 + add1;
    auto cast1 = es::Cast(add2, DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV3(cast1, gamma, beta);
    y = es::Cast(y, DT_FLOAT16);
    auto graph = make_cast1_as_output ?
            graph_builder.BuildAndReset({y, mean, rstd, cast1}) : graph_builder.BuildAndReset({y, mean, rstd});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*mean.GetProducer(),0})
            .CaptureTensor({*add1.GetProducer(),0})
            .CaptureTensor({*add2.GetProducer(),0})
            .CaptureTensor({*cast1.GetProducer(),0});
    return pattern;
}

bool IsTargetPlatform(){
    OPS_LOG_I(kPassName.c_str(), "Begin check platform information");
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    const string soc = platform_info.str_info.short_soc_version;
    bool is_platform910_93 = soc == "Ascend910_93";
    bool is_platform950 = soc == "Ascend950";
    OPS_LOG_I(kPassName.c_str(), "Platform short soc: %s", soc.c_str());
    OP_LOGE_IF(
        !is_platform910_93 && !is_platform950, false,
        kPassName.c_str(), "Platform is not support, only work on Ascend950 or Ascend910_93.");
    return true;
}
bool IsBeginNormAxisRight(const std::unique_ptr<MatchResult> &match_result){
    OPS_LOG_I(kPassName.c_str(), "Begin check is begin_norm_axis right");
    NodeIo layer_norm_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kLayerNormCaptureIdx, layer_norm_node) != SUCCESS, false, kPassName.c_str(),
        "get layernorm node failed.");
    NodeIo add2_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kAdd2CaptureIdx, add2_node) != SUCCESS, false, kPassName.c_str(),
        "get add2 node failed.");
    int begin_norm_axis;
    layer_norm_node.node.GetAttr("begin_norm_axis", begin_norm_axis);
    TensorDesc add2_input0_tensor_desc;
    add2_node.node.GetInputDesc(0, add2_input0_tensor_desc);
    int x1_last_dim = static_cast<int>(add2_input0_tensor_desc.GetShape().GetDimNum()) - 1;
    bool is_axis_last_dim = (begin_norm_axis == -1) || (begin_norm_axis == x1_last_dim);
    OP_LOGE_IF(
        !is_axis_last_dim, false,
        kPassName.c_str(), "begin_norm_axis must be -1 or last axis, begin_norm_axis = %d, x1_last_dim = %d.",
        begin_norm_axis, x1_last_dim);
	OPS_LOG_I(kPassName.c_str(), "All attributes are checked.");
    return true;
}
bool IsAdd1InputValid(const NodeIo &add1_node){
    OPS_LOG_I(kPassName.c_str(), "Begin check is add1 input valid");
    TensorDesc add1_input0_desc;
    add1_node.node.GetInputDesc(0, add1_input0_desc);
    TensorDesc add1_input1_desc;
    add1_node.node.GetInputDesc(1, add1_input1_desc);
    //check shape
    Shape add1_input0_shape = add1_input0_desc.GetShape();
    Shape add1_input1_shape = add1_input1_desc.GetShape();
    OP_LOGE_IF(
        add1_input0_shape.GetDims() == add1_input1_shape.GetDims(), false,
        kPassName.c_str(), "Add1 not support element-wise add.");
    OP_LOGE_IF(
        IsScaler(add1_input0_shape) || IsScaler(add1_input1_shape) , false,
        kPassName.c_str(), "Add1 inputs not support scaler");
    OP_LOGE_IF(
        IsDynamicShape(add1_input0_shape) || IsDynamicShape(add1_input1_shape) , false,
        kPassName.c_str(), "Add1 not support dynamic input");
    OP_LOGE_IF(
        add1_input0_shape.GetDims().back() != add1_input1_shape.GetDims().back(), false,
        kPassName.c_str(), "Only support Add1 inputs have same last dim");
    //check dtype
    OP_LOGE_IF(
        !((add1_input0_desc.GetDataType() == add1_input1_desc.GetDataType()) &&
            ((add1_input0_desc.GetDataType() == DT_FLOAT16) || (add1_input0_desc.GetDataType() == DT_BF16))),
        false, kPassName.c_str(),
        "Only support Add1 inputs have same dtype and must be fp16/bf16, but now input0_dtype is %d, input1_dtype is %d",
        add1_input0_desc.GetDataType(), add1_input1_desc.GetDataType());
	OPS_LOG_I(kPassName.c_str(), "Add1 input is valid");
    return true;
}
bool IsAdd2InputValid(const NodeIo &add1_node, const NodeIo &add2_node){
    OPS_LOG_I(kPassName.c_str(), "Begin check is add2 input valid");
    TensorDesc add1_input0_desc;
    add1_node.node.GetInputDesc(0, add1_input0_desc);
    TensorDesc add2_input0_desc;
    add2_node.node.GetInputDesc(0, add2_input0_desc);
    //check shape
    OP_LOGE_IF(
        !(add1_input0_desc.GetShape().GetDims() == add2_input0_desc.GetShape().GetDims()), false,
        kPassName.c_str(), "only support Add1 input0 and Add2 input0 have same shape.");
    //check dtype
    OP_LOGE_IF(
        !((add1_input0_desc.GetDataType() == add2_input0_desc.GetDataType())),
        false, kPassName.c_str(),
        "Only support Add1 inputs and Add2 inputs have same dtype, but now Add1_input0_dtype is %d, Add2_input0_dtype is %d",
        add1_input0_desc.GetDataType(), add2_input0_desc.GetDataType());
	OPS_LOG_I(kPassName.c_str(), "Add2 input is valid");
    return true;
}
bool IsLayerNormInputValid(const NodeIo &add1_node, const NodeIo &layer_norm_node){
    OPS_LOG_I(kPassName.c_str(), "Begin check is layernorm/layernormV3 input valid");
    TensorDesc add1_input0_desc;
    add1_node.node.GetInputDesc(0, add1_input0_desc);
    TensorDesc layer_norm_input1_desc;
    layer_norm_node.node.GetInputDesc(1, layer_norm_input1_desc);
    TensorDesc layer_norm_input2_desc;
    layer_norm_node.node.GetInputDesc(2, layer_norm_input2_desc);
    //check shape
    Shape layer_norm_input1_shape = layer_norm_input1_desc.GetShape();
    Shape layer_norm_input2_shape = layer_norm_input2_desc.GetShape();
    OP_LOGE_IF(
        (layer_norm_input1_shape.GetDimNum() != 1) ||
        !(layer_norm_input1_shape.GetDimNum() == layer_norm_input2_shape.GetDimNum()), false,
        kPassName.c_str(), "layernorm/layernormV3 only support gamma/beta shape must one dim, and be equal.");
    OP_LOGE_IF(
       IsDynamicShape(layer_norm_input1_shape), false,
        kPassName.c_str(), "layernorm/layernormV3 only support static shape input.");\
    OP_LOGE_IF(
        (layer_norm_input1_shape.GetDim(0) != add1_input0_desc.GetShape().GetDims().back()), false,
        kPassName.c_str(), "layernorm/layernormV3 only support gamma/beta last dim same with add1_input0.");
    //check dtype
    OP_LOGE_IF(
        !((layer_norm_input1_desc.GetDataType() == layer_norm_input2_desc.GetDataType()) &&
            (layer_norm_input1_desc.GetDataType() == DT_FLOAT)), false, kPassName.c_str(),
        "layernorm/layernormV3 only support gamma/beta fp32, but now gamma_dtype is %d, beta_dtype is %d",
        layer_norm_input1_desc.GetDataType(), layer_norm_input2_desc.GetDataType());
	OPS_LOG_I(kPassName.c_str(), "Layernorm/layernormV3 input is valid");
    return true;
}
bool IsAllInputShapeAndDtypeValid(const std::unique_ptr<MatchResult> &match_result){
    OPS_LOG_I(kPassName.c_str(), "Begin check all inputs shape and dtype.");
    NodeIo add1_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kAdd1CaptureIdx, add1_node) != SUCCESS, false, kPassName.c_str(),
        "get add1 node failed.");
    OP_LOGE_IF(
        !IsAdd1InputValid(add1_node), false,
        kPassName.c_str(), "Add1 inputs not valid.");
    NodeIo add2_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kAdd2CaptureIdx, add2_node) != SUCCESS, false, kPassName.c_str(),
        "get add2 node failed.");
    OP_LOGE_IF(
        !IsAdd2InputValid(add1_node, add2_node), false,
        kPassName.c_str(), "Add2 inputs not valid.");
    NodeIo layer_norm_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kLayerNormCaptureIdx, layer_norm_node) != SUCCESS, false, kPassName.c_str(),
        "get layer_norm node failed.");
    OP_LOGE_IF(
        !IsLayerNormInputValid(add1_node, layer_norm_node), false,
        kPassName.c_str(), "layer_norm inputs not valid.");
	OPS_LOG_I(kPassName.c_str(), "All inputs are checked.");
    return true;
}
bool IsCast1HaveControlEdge(const std::unique_ptr<MatchResult> &match_result){
    OPS_LOG_I(kPassName.c_str(), "Begin check is cast_1 node have control edge");
    NodeIo cast1_node;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kCast1CaptureIdx, cast1_node) != SUCCESS, false, kPassName.c_str(),
        "get cast1 node failed.");
    if (cast1_node.node.GetInControlNodes().size() != 0 || cast1_node.node.GetOutControlNodes().size() != 0) {
        OPS_LOG_I(kPassName.c_str(), "cast_1 node have control edge");
        return true;
    }
    return false;
}
}//namespace

std::vector<PatternUniqPtr> AddLayerNormFusionPass::Patterns(){
    OPS_LOG_I(kPassName.c_str(), "Define pattern for AddLayerNormFusionPass");
    std::vector<PatternUniqPtr> pattern_graphs;
    pattern_graphs.emplace_back(MakePatternForLayernorm(false));
    pattern_graphs.emplace_back(MakePatternForLayernorm(true));
    pattern_graphs.emplace_back(MakePatternForLayernormV3(false));
    pattern_graphs.emplace_back(MakePatternForLayernormV3(true));
    return pattern_graphs;
}
bool AddLayerNormFusionPass::MeetRequirements(const std::unique_ptr<MatchResult> &match_result){
    OPS_LOG_I(kPassName.c_str(), "Enter MeetRequirements for AddLayerNormFusionPass");
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    if (!IsTargetPlatform()) {
        OPS_LOG_I(kPassName.c_str(), "Check platform fail");
        return false;
    }
    if (!IsBeginNormAxisRight(match_result)) {
        OPS_LOG_I(kPassName.c_str(), "Chaeck all attr fail");
        return false;
    }
    if (!IsAllInputShapeAndDtypeValid(match_result)) {
        OPS_LOG_I(kPassName.c_str(), "Check all input shape and dtype fail");
        return false;
    }
    if (IsCast1HaveControlEdge(match_result)) {
        OPS_LOG_I(kPassName.c_str(), "Not support cast_1 have control edge.");
        return false;
    }
    return true;
}
GraphUniqPtr AddLayerNormFusionPass::Replacement(const std::unique_ptr<MatchResult> &match_result){
    OPS_LOG_I(kPassName.c_str(), "Enter Replacement for AddLayerNormFusionPass");
    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtpyes;
    std::vector<Format> input_formats;
    GetInputsInfo(subgraph_inputs, input_shapes, input_dtpyes, input_formats);

    auto r_x1 = replace_graph_builder.CreateInput(0, "x1", input_dtpyes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_x2 = replace_graph_builder.CreateInput(1, "x2", input_dtpyes[1], input_formats[1], input_shapes[1].GetDims());
    auto r_gamma = replace_graph_builder.CreateInput(2, "gamma", input_dtpyes[2], input_formats[2], input_shapes[2].GetDims());
    auto r_beta = replace_graph_builder.CreateInput(3, "beta", input_dtpyes[3], input_formats[3], input_shapes[3].GetDims());
    auto r_bias = replace_graph_builder.CreateInput(4, "bias", input_dtpyes[4], input_formats[4], input_shapes[4].GetDims());

    float attr_epsilion;
    NodeIo layer_norm_node;
    if(match_result->GetCapturedTensor(kLayerNormCaptureIdx, layer_norm_node) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "get layernorm node failed.");
    }
    layer_norm_node.node.GetAttr("epsilon", attr_epsilion);
    auto addlayernorm = es::AddLayerNorm(r_x1, r_x2, r_gamma, r_beta, r_bias, attr_epsilion, true);

	GNode addlayernorm_node = *addlayernorm.y.GetProducer();
	auto layernorm_node_format = input_formats[2];
	for (int i = 0; i < 5; i++) {
	    TensorDesc addlayernorm_input_desc;
        addlayernorm_node.GetInputDesc(i, addlayernorm_input_desc);
        addlayernorm_input_desc.SetFormat(layernorm_node_format);
        addlayernorm_node.UpdateInputDesc(i, addlayernorm_input_desc);
	}

    std::vector<es::EsTensorHolder> replace_outputs = {addlayernorm.y, addlayernorm.mean, addlayernorm.rstd};
    std::vector<SubgraphOutput> subgraph_outputs;
    match_result->ToSubgraphBoundary()->GetAllOutputs(subgraph_outputs);
    int output_num = subgraph_outputs.size();
    if (output_num == MATCH_RESULT_OUTPUTS_NUM_IN_SITUATION2) {
        OPS_LOG_I(kPassName.c_str(), "output_num is %d, now in situation 2", output_num);
        replace_outputs.emplace_back(es::Cast(addlayernorm.x, DT_FLOAT));
    }
    GraphUniqPtr replaceGraph = replace_graph_builder.BuildAndReset(replace_outputs);
    //infershape
    if(InferShape(replaceGraph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Infershape for replacement failed.");
    }
    return std::move(replaceGraph);
}
REG_FUSION_PASS(AddLayerNormFusionPass).Stage(CustomPassStage::kAfterInferShape);
}//namespace ops