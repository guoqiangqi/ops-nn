/**
* This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 #include "ge/ge_utils.h"
 #include "../../../../common/inc/error_util.h"
 #include "ge/es_graph_builder.h"
 #include "add_layer_norm_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

/**
 * @brief Define fusion AddLayerNorm pattern (with bias)
 * @details Only support 910_93 and 910_95
 *                    Add
 *                     |
 *                    Add
 *                     |
 *                   Cast       ==>    AddLayerNorm(with bias)
 *                    |                         |
 *                 LayerNorm                  Cast
 *                    |
 *                  Cast
 */

const string FUSION_OP_TYPE = "AddLayerNorm";

namespace {
using UniqueGraphPtr = std::unique_ptr<Graph>;
void MakePatternForLayernorm(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernormFP16");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto gama = graph_builder.CreateInput(2);
    auto beta = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, variance] = es::LayerNorm(cast1, gama, beta);
    y = es::Cast(y, x_datatype);
    auto graph = graph_builder.Build({y, mean, variance});
    graph->DumpToFile(Graph::DumpFormat::kOnnx,"patternForLayernormFP16");
    pattern_graphs.emplace_back(std::move(graph));
}

void MakePatternForLayernormV3(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernormV3");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto gama = graph_builder.CreateInput(2);
    auto beta = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV3(cast1, gama, beta);
    y = es::Cast(y, x_datatype);

    pattern_graphs.emplace_back(graph_builder.Build({y, mean, rstd}));

}

void MakePatternForLayernormV4(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernormV4FP16");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto gama = graph_builder.CreateInput(2);
    auto beta = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto normalized_shape = graph_builder.CreateInput(5);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV4(cast1, normalized_shape, gama, beta);
    y = es::Cast(y, x_datatype);

    pattern_graphs.emplace_back(graph_builder.Build({y, mean, rstd}));
}

// 检查所有输入的dtype
bool CheckAllInputDtype(
    DataType x1_dtype, DataType x2_dtype, DataType gama_dtype, DataType beta_dtype, DataType bias_dtype)
{
    std::cout<<"x1_dtype: "<<x1_dtype<<" "<<"x2_dtype: "<<x2_dtype<<" "<<"gama_dtype: "<<gama_dtype<<std::endl;
    std::cout<<"beta_dtype: "<<beta_dtype<<" "<<"bias_dtype: "<<bias_dtype<<std::endl;
    FUSION_PASS_CHECK(
        !((x1_dtype == x2_dtype) && (x1_dtype == bias_dtype) && ((x1_dtype == DT_FLOAT16) || (x1_dtype == DT_BF16))),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support x1/x2/bias fp16/bf16"), return false);
    FUSION_PASS_CHECK(
        !((gama_dtype == beta_dtype) && (gama_dtype == DT_FLOAT)),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support gamma/beta fp32"), return false);
    return true;
}

// 检查layernorm的attr
bool GetLNV4BeginNormAxis(GNode layer_norm_node, int& begin_norm_axis)
{
    TensorDesc layer_norm_input0;
    layer_norm_node.GetInputDesc(0, layer_norm_input0);
    auto input_shape = layer_norm_input0.GetShape();
    const int32_t input_rank = input_shape.GetDimNum();
    std::cout<<"input_rank: "<<input_rank<<std::endl;

    TensorDesc layer_norm_input1;
    layer_norm_node.GetInputDesc(1, layer_norm_input1);
    auto input_norm_shape = layer_norm_input1.GetOriginShape();
    const int32_t norm_dim = input_norm_shape.GetDimNum() == 0 ? 1 : input_norm_shape.GetDimNum();
    std::cout<<"input_norm_shape.GetDimNum(): "<<input_norm_shape.GetDimNum()<<std::endl;
    std::cout<<"norm_dim: "<<norm_dim<<std::endl;
    FUSION_PASS_CHECK(
        norm_dim <= 0,
        OP_LOGW(
            FUSION_OP_TYPE.c_str(), "normalized_shape can not be -1, but got %s!", input_norm_shape.ToString.c_str()),
        return false);
    begin_norm_axis = input_rank - norm_dim;
    return true;
}
bool ChaeckAllAttr(std::vector<SubgraphInput> subgraph_inputs, bool is_lnv4)
{
    auto layer_norm_node = subgraph_inputs.at(3).GetAllInputs().at(0).node;
    auto add2_node = subgraph_inputs.at(0).GetAllInputs().at(0);
    int begin_norm_axis;
    if (is_lnv4) {
        FUSION_PASS_CHECK(
            !GetLNV4BeginNormAxis(layer_norm_node, begin_norm_axis),
            OP_LOGI(FUSION_OP_TYPE.c_str(), "GetLNV4BeginNormAxis return not change"), return false);
        std::cout<<"begin_norm_axis: "<<begin_norm_axis<<std::endl;
    } else {
        layer_norm_node.GetAttr("begin_norm_axis", begin_norm_axis);
        std::cout<<"begin_norm_axis: "<<begin_norm_axis<<std::endl;
    }
    TensorDesc tensor_desc;
    add2_node.node.GetInputDesc(add2_node.index, tensor_desc);
    int x1_last_dim = static_cast<int>(tensor_desc.GetShape().GetDimNum()) - 1;
    std::cout<<"x1_last_dim: "<<x1_last_dim<<std::endl;

    bool is_axis_last_dim = (begin_norm_axis == -1) || (begin_norm_axis == x1_last_dim);
    std::cout<<"is_axis_last_dim: "<<is_axis_last_dim<<std::endl;
    FUSION_PASS_CHECK(
        !is_axis_last_dim, OP_LOGI(FUSION_OP_TYPE.c_str(), "begin_norm_axis must be -1 or last axis, not change"),
        return false);
    return true;
}

// 检查平台
bool CheckPlatform(bool is_lnv4)
{
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    FUSION_PASS_CHECK(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        OP_LOGW(FUSION_OP_TYPE.c_str(), "Get platform_info failed."), return false);
    const string soc = optional_info.soc_version;
    std::cout<<"platform_info: "<<platform_info.str_info.short_soc_version<<std::endl;
    std::cout<<"soc_version: "<<soc<<std::endl;
    bool is_platform910_93 = platform_info.str_info.short_soc_version == "Ascend910_93";
    bool is_platform910_95 = platform_info.str_info.short_soc_version == "Ascend910_95";
    OP_LOGI(FUSION_OP_TYPE.c_str(), "Platform short soc: %s", platform_info.str_info.short_soc_version.c_str);
    FUSION_PASS_CHECK(
        !is_platform910_93 && !is_platform910_95, OP_LOGW(FUSION_OP_TYPE.c_str(), "Platform short soc is not support"),
        return false);
    FUSION_PASS_CHECK(
        !is_platform910_95 && is_lnv4, OP_LOGW(FUSION_OP_TYPE.c_str(), "LayerNorm only work on 910_95"), return false);
    return true;
}

// 检查所有节点非空
bool CheckAllNodeNotNull(std::vector<NodeIo> input_nodes)
{
    for (const auto& input_node : input_nodes) {
        FUSION_PASS_CHECK(&input_node.node == nullptr, OP_LOGW(FUSION_OP_TYPE.c_str(), "node not null."), return false);
    }
    return true;
}

bool GetLayerNormIsV4(const GNode &layer_norm_node_ptr)
{
    AscendString layer_norm_name;
    layer_norm_node_ptr.GetType(layer_norm_name);
    if (layer_norm_name == "LayerNormV4") {
        return true;
    }
    return false;
}

// 检查所有输入的shape
bool CheckAllInputShape(
    Shape x1_shape, Shape x2_shape, Shape gama_shape, Shape beta_shape, Shape bias_shape, bool is_lnv4)
{
    FUSION_PASS_CHECK(
        x2_shape.GetShapeSize() == -1 && beta_shape.GetShapeSize() == -1,
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support static shape."), return false);
    FUSION_PASS_CHECK(
        x1_shape.GetDims() == bias_shape.GetDims(), OP_LOGW(FUSION_OP_TYPE.c_str(), "not support element-wise add."),
        return false);
    int64_t x2ShapeSize = x2_shape.GetShapeSize();
    int64_t biasShapeSize = bias_shape.GetShapeSize();
    FUSION_PASS_CHECK(
        (x2ShapeSize == 0) || (x2ShapeSize == -1) || (biasShapeSize == 0) || (biasShapeSize == -1),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "Get add bias shape size failed."), return false);
    FUSION_PASS_CHECK(
        !(x1_shape.GetDims() == x2_shape.GetDims()),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support x1/x2 have same shape."), return false);
    FUSION_PASS_CHECK(
        x1_shape.GetDims().back() != bias_shape.GetDims().back(),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support x1/x2/bias have same last dim"), return false);
    FUSION_PASS_CHECK(
        (is_lnv4 && x1_shape.GetDimNum() < bias_shape.GetDimNum()),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "Only support dim of bias lager than dim of x."), return false);
    FUSION_PASS_CHECK(
        (gama_shape.GetDimNum() != 1) || !(gama_shape.GetDimNum() == beta_shape.GetDimNum()),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support gamma/beta shape must one dim, and be equal."), return false);
    FUSION_PASS_CHECK(
        (gama_shape.GetDim(0) != x1_shape.GetDims().back()),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support gamma/beta shape have same last dim."), return false);
    return true;
}
} // namespace

std::vector<std::unique_ptr<Graph>> AddLayerNormPass::PatternGraphs()
{
    std::cout << "Define pattern for AddLayerNormPass" << std::endl;
    std::vector<std::unique_ptr<Graph>> pattern_graphs;
    // layernorm fp16
    MakePatternForLayernorm(pattern_graphs, DT_FLOAT);

    // layernorm bf16
    MakePatternForLayernorm(pattern_graphs, DT_BF16);
    // layernormV3 fp16
    MakePatternForLayernormV3(pattern_graphs, DT_FLOAT);
    // layernormV3 bf16
     MakePatternForLayernormV3(pattern_graphs, DT_BF16);
    // layernormV4 fp16
    MakePatternForLayernormV4(pattern_graphs, DT_FLOAT);
    // layernormV4 bf16
    MakePatternForLayernormV4(pattern_graphs, DT_BF16);

    return pattern_graphs;
}

bool AddLayerNormPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    std::cout<<"Enter MeetRequirements"<<std::endl;
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    std::vector<NodeIo> input_nodes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto boundary_node = subgraph_input.GetAllInputs().at(0);
        AscendString gmane;
        boundary_node.node.GetName(gmane);
        std::cout<<"NodeName: "<<gmane.GetString()<<std::endl;
        input_nodes.emplace_back(boundary_node);
    }

    if (!CheckAllNodeNotNull(input_nodes)) {
        std::cout<<"Have Null Node"<<std::endl;
        return false;
    }

    // 获取所有input tensor 的shape和dtype
    TensorDesc x1_desc;
    input_nodes[0].node.GetInputDesc(input_nodes[0].index, x1_desc);
    std::cout<<"x1_desc: "<<input_nodes[0].index<<std::endl;
    Shape x1_shape = x1_desc.GetShape();
    std::cout<<"x1_shape: "<<x1_shape.GetShapeSize()<<std::endl;
    DataType x1_type = x1_desc.GetDataType();

    TensorDesc x2_desc;
    input_nodes[1].node.GetInputDesc(input_nodes[1].index, x2_desc);
    std::cout<<"x2_desc: "<<input_nodes[1].index<<std::endl;
    Shape x2_shape = x2_desc.GetShape();
    DataType x2_type = x2_desc.GetDataType();

    TensorDesc gama_desc;
    input_nodes[2].node.GetInputDesc(input_nodes[2].index, gama_desc);
    std::cout<<"gama_desc: "<<input_nodes[2].index<<std::endl;
    Shape gama_shape = gama_desc.GetShape();
    std::cout<<"gama_shape: "<<gama_shape.GetShapeSize()<<std::endl;
    DataType gama_type = gama_desc.GetDataType();

    TensorDesc beta_desc;
    input_nodes[3].node.GetInputDesc(input_nodes[3].index, beta_desc);
    std::cout<<"beta_desc: "<<input_nodes[3].index<<std::endl;
    Shape beta_shape = beta_desc.GetShape();
    DataType beta_type = beta_desc.GetDataType();

    TensorDesc bias_desc;
    input_nodes[4].node.GetInputDesc(input_nodes[4].index, bias_desc);
    std::cout<<"bias_desc: "<<input_nodes[4].index<<std::endl;
    Shape bias_shape = bias_desc.GetShape();
    DataType bias_type = bias_desc.GetDataType();

    // is_lnv4 赋初值
    auto layer_norm_node_ptr = subgraph_inputs.at(2).GetAllInputs().at(0).node;
    bool is_lnv4 = GetLayerNormIsV4(layer_norm_node_ptr);

    // Check
    // if (!CheckPlatform(is_lnv4)) {
    //     return false;
    // }
    if (!ChaeckAllAttr(subgraph_inputs, is_lnv4)) {
        std::cout<<"ChaeckAllAttr Fail"<<std::endl;
        return false;
    }
    if (!CheckAllInputShape(x1_shape, x2_shape, gama_shape, beta_shape, bias_shape, is_lnv4)) {
        std::cout<<"CheckAllInputShape Fail"<<std::endl;
        return false;
    }
    if (!CheckAllInputDtype(x1_type, x2_type, gama_type, beta_type, bias_type)) {
        std::cout<<"CheckAllInputDtype Fail"<<std::endl;
        return false;
    }
    return true;
}

std::unique_ptr<Graph> AddLayerNormPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    std::cout << "Define Replacement for AddLayerNormPass" << std::endl;
    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto r_x1 = replace_graph_builder.CreateInput(0);
    auto r_x2 = replace_graph_builder.CreateInput(1);
    auto r_bias = replace_graph_builder.CreateInput(4);
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    auto layer_norm_node_ptr = subgraph_inputs.at(2).GetAllInputs().at(0).node;
    bool is_lnv4 = GetLayerNormIsV4(layer_norm_node_ptr);
    es::AddLayerNormOutput addlayernorm;

    if (is_lnv4) {
        TensorDesc gama_shape;
        TensorDesc beta_shape;
        bool is_need_gama = layer_norm_node_ptr.GetInputDesc(2, gama_shape);
        bool is_need_beta = layer_norm_node_ptr.GetInputDesc(3, beta_shape);
        std::cout << "is_need_gama: " << is_need_gama << std::endl;
        std::cout << "is_need_beta: " << is_need_beta << std::endl;

        TensorDesc normalized_shape;
        layer_norm_node_ptr.GetInputDesc(1, normalized_shape);
        Shape fill_shape = normalized_shape.GetOriginShape();
        es::EsTensorHolder r_gama;
        es::EsTensorHolder r_beta;
        if (is_need_gama) {
            std::cout << "gamma need fill" << std::endl;
            std::vector<float32_t> fill_gama_value(fill_shape.GetShapeSize(), 1.0);
            r_gama = replace_graph_builder.CreateConst(fill_gama_value, fill_shape.GetDims());
            if (r_gama.GetCTensorHolder() == nullptr) {std::cout << "r_gama is nullptr" << std::endl;}
        } else {
            r_gama = replace_graph_builder.CreateInput(2);
        }
        if (is_need_beta) {
            std::cout << "beta need fill" << std::endl;
            std::vector<float32_t> fill_beta_value(fill_shape.GetShapeSize(), 0.0);
            r_beta = replace_graph_builder.CreateConst(fill_beta_value, fill_shape.GetDims());
        } else {
            r_beta = replace_graph_builder.CreateInput(3);
        }
        addlayernorm = es::AddLayerNorm(r_x1, r_x2, r_gama, r_beta, r_bias);
    } else {
        auto r_gama = replace_graph_builder.CreateInput(2);
        auto r_beta = replace_graph_builder.CreateInput(3);
        addlayernorm = es::AddLayerNorm(r_x1, r_x2, r_gama, r_beta, r_bias);
    }
    std::unique_ptr<Graph> replaceGraph =
        replace_graph_builder.Build({addlayernorm.y, addlayernorm.mean, addlayernorm.rstd});
    // 填充shape
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    GeUtils::InferShape(*replaceGraph, input_shapes);
    return std::move(replaceGraph);
}
REG_FUSION_PASS(AddLayerNormPass).Stage(CustomPassStage::kBeforeInferShape);