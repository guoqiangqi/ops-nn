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

#include <reduce/reduce_tiling.h>

static constexpr int ADD_LAYERNORM_INPUTS_NUM_IN_STUATION2 = 4;
using namespace ge;
using namespace fe;
using namespace fusion;

/**
 * @brief Define fusion AddLayerNorm pattern (with bias)
 * @details Only support 910_93 and 910_95
 *             Add                                               Add
 *              |                                                 |
 *            Add                                                Add
 *              |                                                 |
 *            Cast      ==>    AddLayerNorm(with bias)          Cast   —————  ====>  AddLayerNorm(with bias)
 *             |                                                 |          |                |
 *          LayerNorm                                         LayerNorm    op               cast
 *             |                                                 |                           |
 *           Cast                                               Cast                        op
 */

const string FUSION_OP_TYPE = "AddLayerNorm";

namespace {
using UniqueGraphPtr = std::unique_ptr<Graph>;

void MakePatternForLayernorm(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernorm");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto gama = graph_builder.CreateInput(2);
    auto beta = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, variance] = es::LayerNorm(cast1, gama, beta);
    y = es::Cast(y, x_datatype);
    auto graph = graph_builder.Build({y, mean, variance});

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
    auto graph_builder = es::EsGraphBuilder("patternForLayernormV4");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto gama = graph_builder.CreateInput(2);
    auto beta = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto normalized_shape = graph_builder.CreateInput(5);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV4(cast1, normalized_shape, gama, beta);
    y = es::Cast(y, x_datatype);
    auto graph = graph_builder.Build({y, mean, rstd});
    //graph->DumpToFile(Graph::DumpFormat::kOnnx,"patternForLayernormV4FP16");
    pattern_graphs.emplace_back(std::move(graph));
}
void MakePatternForLayernormV4NoGammaBeta(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernormV4NoGammaBeta");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto bias = graph_builder.CreateInput(3);
    auto normalized_shape = graph_builder.CreateInput(2);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV4(cast1, normalized_shape);
    y = es::Cast(y, x_datatype);
    auto graph = graph_builder.Build({y, mean, rstd});
    //graph->DumpToFile(Graph::DumpFormat::kOnnx,"patternForLayernormV4NoGammaBetaFP16");
    pattern_graphs.emplace_back(std::move(graph));
}
void MakePatternForLayernormV4NoBeta(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernormV4NoBeta");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto normalized_shape = graph_builder.CreateInput(2);
    auto gama = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV4(cast1, normalized_shape, gama);
    y = es::Cast(y, x_datatype);
    auto graph = graph_builder.Build({y, mean, rstd});
    graph->DumpToFile(Graph::DumpFormat::kOnnx,"patternForLayernormV4NoBetaFP16");
    pattern_graphs.emplace_back(std::move(graph));
}
void MakePatternForLayernormV4NoGamma(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernormV4NoBeta");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto normalized_shape = graph_builder.CreateInput(2);
    auto beta = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV4(cast1, normalized_shape, nullptr, beta);
    y = es::Cast(y, x_datatype);
    auto graph = graph_builder.Build({y, mean, rstd});
    graph->DumpToFile(Graph::DumpFormat::kOnnx,"patternForLayernormV4NoBetaFP16");
    pattern_graphs.emplace_back(std::move(graph));
}
void MakePatternForLayernormS2(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernormS2");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto gama = graph_builder.CreateInput(2);
    auto beta = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, variance] = es::LayerNorm(cast1, gama, beta);
    y = es::Cast(y, x_datatype);

    pattern_graphs.emplace_back(graph_builder.Build({y, mean, variance, cast1}));
}
void MakePatternForLayernormV3S2(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernormV3S2");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto gama = graph_builder.CreateInput(2);
    auto beta = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV3(cast1, gama, beta);
    y = es::Cast(y, x_datatype);

    pattern_graphs.emplace_back(graph_builder.Build({y, mean, rstd, cast1}));
}
void MakePatternForLayernormV4S2(std::vector<std::unique_ptr<Graph>>& pattern_graphs, DataType x_datatype)
{
    auto graph_builder = es::EsGraphBuilder("patternForLayernormV4S2");
    auto x1 = graph_builder.CreateInput(0);
    auto x2 = graph_builder.CreateInput(1);
    auto gama = graph_builder.CreateInput(2);
    auto beta = graph_builder.CreateInput(3);
    auto bias = graph_builder.CreateInput(4);
    auto cast1 = es::Cast(x1 + (x2 + bias), DT_FLOAT);
    auto [y, mean, rstd] = es::LayerNormV4(cast1, gama, beta);
    y = es::Cast(y, x_datatype);

    pattern_graphs.emplace_back(graph_builder.Build({y, mean, rstd, cast1}));
}

bool CheckAllInputDtype(std::vector<DataType> input_dtypes)
{
    std::cout<<"ENter CheckAllInputDtype"<<std::endl;
    DataType x1_dtype = input_dtypes[0];
    DataType x2_dtype = input_dtypes[1];
    DataType gama_dtype = input_dtypes[2];
    DataType beta_dtype = input_dtypes[3];
    DataType bias_dtype = input_dtypes[4];
    std::cout<<"x1_dtype: "<<x1_dtype<<std::endl;
    std::cout<<"x2_dtype: "<<x2_dtype<<std::endl;
    std::cout<<"gama_dtype: "<<gama_dtype<<std::endl;
    std::cout<<"beta_dtype: "<<beta_dtype<<std::endl;
    std::cout<<"bias_dtype: "<<bias_dtype<<std::endl;
    FUSION_PASS_CHECK(
        !((x1_dtype == x2_dtype) && (x1_dtype == bias_dtype) && ((x1_dtype == DT_FLOAT16) || (x1_dtype == DT_BF16))),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support x1/x2/bias fp16/bf16"), return false);
    FUSION_PASS_CHECK(
        !((gama_dtype == beta_dtype) && (gama_dtype == DT_FLOAT)),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support gamma/beta fp32"), return false);
    return true;
}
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
bool CheckPlatform(bool is_lnv4)
{
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    //std::cout<<"platform_info: "<<platform_info.str_info.short_soc_version<<std::endl;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion( platform_info, optional_info) != SUCCESS) {
        std::cout<<"Get platform_info failed."<<std::endl;
    }

    FUSION_PASS_CHECK(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        OP_LOGW(FUSION_OP_TYPE.c_str(), "Get platform_info failed."), return false);
    const string soc = platform_info.str_info.short_soc_version;
    std::cout<<"soc_version: "<<soc<<std::endl;
    bool is_platform910_93 = soc == "Ascend910_93";
    bool is_platform910_95 = soc == "Ascend910_95";
    OP_LOGI(FUSION_OP_TYPE.c_str(), "Platform short soc: %s", platform_info.str_info.short_soc_version.c_str);
    FUSION_PASS_CHECK(
        !is_platform910_93 && !is_platform910_95, OP_LOGW(FUSION_OP_TYPE.c_str(), "Platform short soc is not support"),
        return false);
    FUSION_PASS_CHECK(
        !is_platform910_95 && is_lnv4, OP_LOGW(FUSION_OP_TYPE.c_str(), "LayerNormV4 only work on 910_95"), return false);
    return true;
}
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
bool CheckAllInputShape(std::vector<Shape> input_shapes, bool is_lnv4)
{
    Shape x1_shape = input_shapes[0];
    Shape x2_shape = input_shapes[1];
    Shape gama_shape = input_shapes[2];
    Shape beta_shape = input_shapes[3];
    Shape bias_shape = input_shapes[4];
    std::cout<<"x1_shape: "<<x1_shape.GetShapeSize()<<std::endl;
    std::cout<<"x2_shape: "<<x2_shape.GetShapeSize()<<std::endl;
    std::cout<<"gama_shape: "<<gama_shape.GetShapeSize()<<std::endl;
    std::cout<<"beta_shape: "<<beta_shape.GetShapeSize()<<std::endl;
    std::cout<<"bias_shape: "<<bias_shape.GetShapeSize()<<std::endl;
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
    if (gama_shape.GetShapeSize() != 0) {
        FUSION_PASS_CHECK(
        (gama_shape.GetDim(0) != x1_shape.GetDims().back()),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support gamma/x1 shape have same last dim."), return false);
    }
    if (beta_shape.GetShapeSize() != 0) {
        FUSION_PASS_CHECK(
        (beta_shape.GetDim(0) != x1_shape.GetDims().back()),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support beta/x1 shape have same last dim."), return false);
    }
    if (beta_shape.GetShapeSize() != 0 && gama_shape.GetShapeSize() != 0) {
        FUSION_PASS_CHECK(
        (gama_shape.GetDimNum() != 1) || !(gama_shape.GetDimNum() == beta_shape.GetDimNum()),
        OP_LOGW(FUSION_OP_TYPE.c_str(), "only support gamma/beta shape must one dim, and be equal."), return false);
    }
    return true;
}

void InferShape(std::unique_ptr<Graph>& replaceGraph, std::vector<SubgraphInput>& subgraph_inputs)
{
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    GeUtils::InferShape(*replaceGraph, input_shapes);
}

bool IsNeedToFillGamma(GNode layer_norm_node)
{
    TensorDesc tensor_desc;
    std::cout<<"layer_node_input_size: "<<layer_norm_node.GetInputsSize()<<std::endl;
    int32_t tensor_index;
    layer_norm_node.GetInputIndexByName("gamma", tensor_index);
    std::cout<<"tensor_index: "<<tensor_index<<std::endl;
    if (layer_norm_node.GetInDataNodesAndPortIndexs(2).first == nullptr) {
        return true;
    }
    return false;
    // if (layer_norm_node.GetInputDesc(2, tensor_desc) == SUCCESS) {
    //     std::cout <<" no need to fill gama: "<<std::endl;
    //     return false;
    // }
    // return true;
}
bool IsNeedToFillBeta(GNode layer_norm_node)
{
    TensorDesc tensor_desc;
    int32_t tensor_index;
    layer_norm_node.GetInputIndexByName("beta", tensor_index);
    std::cout<<"tensor_index: "<<tensor_index<<std::endl;
    if (layer_norm_node.GetInDataNodesAndPortIndexs(3).first == nullptr) {
        return true;
    }
    return false;
    // if (layer_norm_node.GetInputDesc(3,tensor_desc) == SUCCESS) {
    //     std::cout <<" no need to fill beta: "<<std::endl;
    //     return false;
    // }
    // return true;
}
es::EsTensorHolder CreateGamma(GNode layer_norm_node, es::EsGraphBuilder &graph_builder)
{
    TensorDesc normalized_shape;
    layer_norm_node.GetInputDesc(1, normalized_shape);
    std::cout<<"normalize_shape: "<<normalized_shape.GetShape().GetShapeSize()<<std::endl;
    Shape fill_shape = normalized_shape.GetShape();
    if (IsNeedToFillGamma(layer_norm_node)) {
        std::cout << "gamma need fill" << std::endl;
        std::vector<float32_t> fill_gama_value(fill_shape.GetShapeSize(), 1.0);
        std::cout<<fill_gama_value[0]<<std::endl;
        std::cout<<fill_shape.GetDims()[0]<<std::endl;
        es::EsTensorHolder gamma_tensor = graph_builder.CreateConst(fill_gama_value, fill_shape.GetDims());
        return gamma_tensor;
    }
    return graph_builder.CreateInput(4);
}
es::EsTensorHolder CreateBeta(GNode layer_norm_node, es::EsGraphBuilder &graph_builder)
{
    TensorDesc normalized_shape;
    layer_norm_node.GetInputDesc(1, normalized_shape);
    Shape fill_shape = normalized_shape.GetShape();
    if (IsNeedToFillBeta(layer_norm_node)) {
        std::cout << "beta need fill" << std::endl;
        std::vector<float32_t> fill_beta_value(fill_shape.GetShapeSize(), 0.0);
        return  graph_builder.CreateConst(fill_beta_value, fill_shape.GetDims());
    }
    if (IsNeedToFillGamma(layer_norm_node)) {
        return  graph_builder.CreateInput(4);
    }
    return  graph_builder.CreateInput(5);
}

void GetInputShapeAndDtype(std::vector<Shape> &input_shapes, std::vector<DataType> &input_dtypes, const std::vector<NodeIo> &input_nodes)
{
    std::cout<<"Enter GetInputShapeAndDtype"<<std::endl;
    for (const auto& input_node : input_nodes) {
        AscendString node_type;
        input_node.node.GetType(node_type);
        std::cout<<node_type.GetString()<<": "<<std::endl;
        TensorDesc tensor_desc;
        input_node.node.GetInputDesc(input_node.index, tensor_desc);
        if (node_type == "Add") {
            auto prev_second_node = input_node.node.GetInDataNodesAndPortIndexs(1);
            AscendString prev_node_name;
            prev_second_node.first->GetType(prev_node_name);
            //x1
            if (prev_node_name == "Add") {
                std::cout<<"this is add1"<<std::endl;
                input_shapes[0] = tensor_desc.GetShape();
                input_dtypes[0] = tensor_desc.GetDataType();
            } else {
                //x2
                std::cout<<"this is add0"<<std::endl;
                if (input_node.index == 0) {
                    input_shapes[1] = tensor_desc.GetShape();
                    input_dtypes[1] = tensor_desc.GetDataType();
                } else if (input_node.index == 1) {
                    //bias
                    input_shapes[4] = tensor_desc.GetShape();
                    input_dtypes[4] = tensor_desc.GetDataType();
                }
            }
        } else if (node_type == "LayerNorm" || node_type == "LayerNormV3") {
            //gama
            if (input_node.index == 1) {
                input_shapes[2] = tensor_desc.GetShape();
                input_dtypes[2] = tensor_desc.GetDataType();
            } else if (input_node.index == 2) {
                //beta
                input_shapes[3] = tensor_desc.GetShape();
                input_dtypes[3] = tensor_desc.GetDataType();
            }
        } else if (node_type == "LayerNormV4") {
            //gama
            if (input_node.index == 2) {
                input_shapes[2] = tensor_desc.GetShape();
                input_dtypes[2] = tensor_desc.GetDataType();
            } else if (input_node.index == 3) {
                //beta
                input_shapes[3] = tensor_desc.GetShape();
                input_dtypes[3] = tensor_desc.GetDataType();
            }
        }


    }
}

} // namespace

std::vector<std::unique_ptr<Graph>> AddLayerNormPass::PatternGraphs()
{
    std::cout << "Define pattern for AddLayerNormPass" << std::endl;
    std::vector<std::unique_ptr<Graph>> pattern_graphs;

    MakePatternForLayernorm(pattern_graphs, DT_FLOAT16);
    MakePatternForLayernorm(pattern_graphs, DT_BF16);
    MakePatternForLayernormV3(pattern_graphs, DT_FLOAT16);
    MakePatternForLayernormV3(pattern_graphs, DT_BF16);
    MakePatternForLayernormV4(pattern_graphs, DT_FLOAT16);
    MakePatternForLayernormV4(pattern_graphs, DT_BF16);
    MakePatternForLayernormV4NoGammaBeta(pattern_graphs, DT_FLOAT16);
    MakePatternForLayernormV4NoGamma(pattern_graphs, DT_FLOAT16);
    MakePatternForLayernormV4NoBeta(pattern_graphs, DT_FLOAT16);
    MakePatternForLayernormS2(pattern_graphs,DT_FLOAT16);
    MakePatternForLayernormS2(pattern_graphs,DT_BF16);
    MakePatternForLayernormV3S2(pattern_graphs,DT_FLOAT16);
    MakePatternForLayernormV3S2(pattern_graphs,DT_BF16);
    MakePatternForLayernormV4S2(pattern_graphs,DT_FLOAT16);
    MakePatternForLayernormV4S2(pattern_graphs,DT_BF16);

    return pattern_graphs;
}

bool AddLayerNormPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    std::cout<<"Enter MeetRequirements"<<std::endl;
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    // is_lnv4 赋初值
    auto layer_norm_node = subgraph_inputs.at(2).GetAllInputs().at(0).node;
    AscendString nodeName;
    layer_norm_node.GetType(nodeName);
    std::cout<<"layer_norm_node name: "<<nodeName.GetString()<<std::endl;
    bool is_lnv4 = GetLayerNormIsV4(layer_norm_node);

    std::vector<NodeIo> input_nodes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto boundary_node = subgraph_input.GetAllInputs().at(0);
        AscendString gmane;
        boundary_node.node.GetName(gmane);
        std::cout<<"InputNodeName: "<<gmane.GetString()<<std::endl;
        input_nodes.emplace_back(boundary_node);
    }
    if (!CheckAllNodeNotNull(input_nodes)) {
        std::cout<<"Have Null Node"<<std::endl;
        return false;
    }

    // 获取所有input tensor 的shape和dtype
    std::vector<Shape> input_shapes;
    input_shapes.resize(5);
    std::vector<DataType> input_dtypes;
    input_dtypes.resize(5);

    GetInputShapeAndDtype(input_shapes, input_dtypes, input_nodes);

    if (!CheckPlatform(is_lnv4)) {
         return false;
    }

    if (!ChaeckAllAttr(subgraph_inputs, is_lnv4)) {
        std::cout<<"ChaeckAllAttr Fail"<<std::endl;
        return false;
    }
    if (!CheckAllInputShape(input_shapes, is_lnv4)) {
        std::cout<<"CheckAllInputShape Fail"<<std::endl;
        return false;
    }
    if (!CheckAllInputDtype(input_dtypes)) {
        std::cout<<"CheckAllInputDtype Fail"<<std::endl;
        return false;
    }
    return true;
}

std::unique_ptr<Graph> AddLayerNormPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto r_x1 = replace_graph_builder.CreateInput(0);
    auto r_x2 = replace_graph_builder.CreateInput(1);
    auto r_bias = replace_graph_builder.CreateInput(2);

    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    auto layer_norm_node = subgraph_inputs.at(2).GetAllInputs().at(0).node;
    bool is_lnv4 = GetLayerNormIsV4(layer_norm_node);

    es::EsTensorHolder r_normalize_shape;
    es::EsTensorHolder r_gama;
    es::EsTensorHolder r_beta;

    if (is_lnv4) {
        r_normalize_shape = replace_graph_builder.CreateInput(3);
        r_gama = CreateGamma(layer_norm_node, replace_graph_builder);
        r_beta = CreateBeta(layer_norm_node, replace_graph_builder);
    } else {
        r_gama = replace_graph_builder.CreateInput(3);
        r_beta = replace_graph_builder.CreateInput(4);
    }
    //此处应检查r_gama、r_beta是否为空
    es::AddLayerNormOutput addlayernorm = es::AddLayerNorm(r_x1, r_x2, r_gama, r_beta, r_bias);
    //此处应检查addlayernorm.y/mean/rstd是否为空
    std::vector<es::EsTensorHolder> replace_outputs;
    replace_outputs.emplace_back(addlayernorm.y);
    replace_outputs.emplace_back(addlayernorm.mean);
    replace_outputs.emplace_back(addlayernorm.rstd);

    std::vector<SubgraphOutput> subgraph_outputs;
    match_result->ToSubgraphBoundary()->GetAllOutputs(subgraph_outputs);

    for (const auto& subgraph_output : subgraph_outputs) {
        NodeIo boundary_node;
        subgraph_output.GetOutput(boundary_node);
        AscendString gmane;
        boundary_node.node.GetName(gmane);
        std::cout<<"OuputNodeName: "<<gmane.GetString()<<std::endl;
    }
    int output_num = subgraph_outputs.size();
    std::cout<<"output_num: "<<output_num<<std::endl;
    if (output_num == ADD_LAYERNORM_INPUTS_NUM_IN_STUATION2) {
        replace_outputs.emplace_back(es::Cast(addlayernorm.x, DT_FLOAT));
    }
    std::cout<<"replace_outputs size"<<replace_outputs.size()<<std::endl;
    std::unique_ptr<Graph> replaceGraph = replace_graph_builder.Build(replace_outputs);
    std::cout<<"after Build"<<std::endl;
    if (r_normalize_shape.GetProducer() != nullptr) {
        //replace_outputs.emplace_back(r_normalize_shape);
        std::cout<<"AddControlEdge"<<std::endl;
        auto ret = replaceGraph->AddControlEdge(*r_normalize_shape.GetProducer(),*addlayernorm.y.GetProducer());
        std::cout<<ret<<std::endl;
    }
    replaceGraph->DumpToFile(Graph::DumpFormat::kOnnx,"replacePatternForLayernormV4FP16");
    InferShape(replaceGraph, subgraph_inputs);
    return std::move(replaceGraph);
}
REG_FUSION_PASS(AddLayerNormPass).Stage(CustomPassStage::kAfterInferShape);