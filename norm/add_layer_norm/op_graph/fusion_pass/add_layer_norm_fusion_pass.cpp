//
// Created by s00937318 on 2025/10/24.
//
#include <iostream>
#include <memory>
#include "build/generated_ops/es_all_ops.h"
#include "ge/fusion/pattern_matcher.h"
#include "ge/ge_utils.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "../../../../common/inc/error_util.h"
//#include "ge_common/ge_api_error_codes.h"
#include "platform/platform_info.h"
#include "op_common/op_host/util/shape_util.h"
#include "ge/es_graph_builder.h"

using namespace ge;
using namespace fe;
using namespace fusion;

/**
 * @brief
 *
 *
 *
 *
 */

const string FUSION_OP_TYPE = "AddLayerNorm";

class AddLayerNormPass : public PatternFusionPass {
protected:

    void MakePatternForLayernorm(std::vector<std::unique_ptr<Graph>>& pattern_graphs)
    {
        auto graph_builder = es::EsGraphBuilder("patternForLayernormFP16");
        auto x1 = graph_builder.CreateInput(0);
        auto x2 = graph_builder.CreateInput(1);
        auto gama = graph_builder.CreateInput(2);
        auto beta = graph_builder.CreateInput(3);
        auto bias = graph_builder.CreateInput(4);
        auto add1 = es::Add(x2,bias);
        auto add2 = es::Add(x1,add1);
        auto cast1 = es::Cast(add2,DT_FLOAT);
        auto layernorm = es::LayerNorm(cast1,gama,beta);
        auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);
        graph_builder.SetOutput(cast2,0);
        graph_builder.SetOutput(layernorm.mean,1);
        graph_builder.SetOutput(layernorm.variance,2);
        pattern_graphs.emplace_back(graph_builder.Build({cast2,layernorm.mean,layernorm.variance}));

        auto graph_builder1 = es::EsGraphBuilder("patternForLayernormBF16");
        auto x1_ = graph_builder1.CreateInput(0);
        auto x2_ = graph_builder1.CreateInput(1);
        auto gama_ = graph_builder1.CreateInput(2);
        auto beta_ = graph_builder1.CreateInput(3);
        auto bias_ = graph_builder1.CreateInput(4);
        auto add1_ = es::Add(x2_,bias_);
        auto add2_ = es::Add(x1_,add1_);
        auto cast1_ = es::Cast(add2_,DT_FLOAT);
        auto layernorm_ = es::LayerNorm(cast1_,gama_,beta_);
        auto cast2_ = es::Cast(layernorm_.y,DT_BF16);
        graph_builder1.SetOutput(cast2_,0);
        graph_builder1.SetOutput(layernorm_.mean,1);
        graph_builder1.SetOutput(layernorm_.variance,2);
        pattern_graphs.emplace_back(graph_builder1.Build({cast2_,layernorm_.mean,layernorm_.variance}));
    }

    void MakePatternForLayernormV3(std::vector<std::unique_ptr<Graph>>& pattern_graphs)
    {
        auto graph_builder = es::EsGraphBuilder("patternForLayernormV3FP16");
        auto x1 = graph_builder.CreateInput(0);
        auto x2 = graph_builder.CreateInput(1);
        auto gama = graph_builder.CreateInput(2);
        auto beta = graph_builder.CreateInput(3);
        auto bias = graph_builder.CreateInput(4);
        auto add1 = es::Add(x2,bias);
        auto add2 = es::Add(x1,add1);
        auto cast1 = es::Cast(add2,DT_FLOAT);
        auto layernorm = es::LayerNormV3(cast1,gama,beta);
        auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);
        graph_builder.SetOutput(cast2,0);
        graph_builder.SetOutput(layernorm.mean,1);
        graph_builder.SetOutput(layernorm.rstd,2);
        pattern_graphs.emplace_back(graph_builder.Build({cast2,layernorm.mean,layernorm.rstd}));

        auto graph_builder1 = es::EsGraphBuilder("patternForLayernormBF16");
        auto x1_ = graph_builder1.CreateInput(0);
        auto x2_ = graph_builder1.CreateInput(1);
        auto gama_ = graph_builder1.CreateInput(2);
        auto beta_ = graph_builder1.CreateInput(3);
        auto bias_ = graph_builder1.CreateInput(4);
        auto add1_ = es::Add(x2_,bias_);
        auto add2_ = es::Add(x1_,add1_);
        auto cast1_ = es::Cast(add2_,DT_FLOAT);
        auto layernorm_ = es::LayerNormV3(cast1_,gama_,beta_);
        auto cast2_ = es::Cast(layernorm_.y,DT_BF16);
        graph_builder1.SetOutput(cast2_,0);
        graph_builder1.SetOutput(layernorm_.mean,1);
        graph_builder1.SetOutput(layernorm_.rstd,2);
        pattern_graphs.emplace_back(graph_builder1.Build({cast2_,layernorm_.mean,layernorm_.rstd}));
    }

    void MakePatternForLayernormV4(std::vector<std::unique_ptr<Graph>>& pattern_graphs)
    {
        auto graph_builder = es::EsGraphBuilder("patternForLayernormV4FP16");
        auto x1 = graph_builder.CreateInput(0);
        auto x2 = graph_builder.CreateInput(1);
        auto gama = graph_builder.CreateInput(2);
        auto beta = graph_builder.CreateInput(3);
        auto bias = graph_builder.CreateInput(4);
        auto add1 = es::Add(x2,bias);
        auto add2 = es::Add(x1,add1);
        auto cast1 = es::Cast(add2,DT_FLOAT);
        auto layernorm = es::LayerNormV4(cast1,gama,beta);
        auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);
        graph_builder.SetOutput(cast2,0);
        graph_builder.SetOutput(layernorm.mean,1);
        graph_builder.SetOutput(layernorm.rstd,2);
        pattern_graphs.emplace_back(graph_builder.Build({cast2,layernorm.mean,layernorm.rstd}));

        auto graph_builder1 = es::EsGraphBuilder("patternForLayernormBF16");
        auto x1_ = graph_builder1.CreateInput(0);
        auto x2_ = graph_builder1.CreateInput(1);
        auto gama_ = graph_builder1.CreateInput(2);
        auto beta_ = graph_builder1.CreateInput(3);
        auto bias_ = graph_builder1.CreateInput(4);
        auto add1_ = es::Add(x2_,bias_);
        auto add2_ = es::Add(x1_,add1_);
        auto cast1_ = es::Cast(add2_,DT_FLOAT);
        auto layernorm_ = es::LayerNormV4(cast1_,gama_,beta_);
        auto cast2_ = es::Cast(layernorm_.y,DT_BF16);
        graph_builder1.SetOutput(cast2_,0);
        graph_builder1.SetOutput(layernorm_.mean,1);
        graph_builder1.SetOutput(layernorm_.rstd,2);
        pattern_graphs.emplace_back(graph_builder1.Build({cast2_,layernorm_.mean,layernorm_.rstd}));
    }

    std::vector<std::unique_ptr<Graph>> PatternGraphs() override
    {
        std::cout << "Define pattern for AddLayerNormPass" << std::endl;
        std::vector<std::unique_ptr<Graph>> pattern_graphs;
        //layernorm
        MakePatternForLayernorm(pattern_graphs);
        //layernormV3
        MakePatternForLayernormV3(pattern_graphs);
        //layernormV4 ??nomalized_shape如何赋值？？
        MakePatternForLayernormV4(pattern_graphs);
        return pattern_graphs;
    }

    //检查所有输入的shape
    bool CheckAllInputShape(Shape x1_shape, Shape x2_shape, Shape gama_shape, Shape beta_shape, Shape bias_shape, bool is_lnv4)
    {
        FUSION_PASS_CHECK(x2_shape.GetShapeSize() == -1 && beta_shape.GetShapeSize() == -1,
            OP_LOGW(FUSION_OP_TYPE.c_str(), "only support static shape."),
            return false);
        FUSION_PASS_CHECK(x1_shape.GetDims() == bias_shape.GetDims(),
            OP_LOGW(FUSION_OP_TYPE.c_str(), "not support element-wise add."),
            return false);
        int64_t x2ShapeSize = x2_shape.GetShapeSize();
        int64_t biasShapeSize = bias_shape.GetShapeSize();
        FUSION_PASS_CHECK((x2ShapeSize == 0) ||(x2ShapeSize == -1) || (biasShapeSize == 0) || (biasShapeSize == -1),
            OP_LOGW(FUSION_OP_TYPE.c_str(), "Get add bias shape size failed."),
            return false);
        FUSION_PASS_CHECK(!(x1_shape.GetDims() == x2_shape.GetDims()),
            OP_LOGW(FUSION_OP_TYPE.c_str(), "only support x1/x2 have same shape."),
            return false);
        FUSION_PASS_CHECK(x1_shape.GetDims().back() != bias_shape.GetDims().back(),
            OP_LOGW(FUSION_OP_TYPE.c_str(), "only support x1/x2/bias have same last dim"),
            return false);
        FUSION_PASS_CHECK((is_lnv4 && x1_shape.GetDimNum() < bias_shape.GetDimNum()),
            OP_LOGW(FUSION_OP_TYPE.c_str(), "Only support dim of bias lager than dim of x."),
            return false);
        FUSION_PASS_CHECK((gama_shape.GetDimNum() != 1) || !(gama_shape.GetDimNum() == beta_shape.GetDimNum()),
            OP_LOGW(FUSION_OP_TYPE.c_str(), "only support gamma/beta shape must one dim, and be equal."),
            return false);
        FUSION_PASS_CHECK((gama_shape.GetDim(0) != x1_shape.GetDims().back()),
            OP_LOGW(FUSION_OP_TYPE.c_str(), "only support gamma/beta shape have same last dim."),
            return false);
        return true;
    }

    //检查所有输入的dtype
    bool CheckAllInputDtype(DataType x1_dtype, DataType x2_dtype, DataType gama_dtype, DataType beta_dtype, DataType bias_dtype)
    {
        FUSION_PASS_CHECK(!((x1_dtype == x2_dtype) && (x1_dtype == bias_dtype) && ((x1_dtype == DT_FLOAT16) || (x1_dtype == DT_BF16))),
            OP_LOGW(FUSION_OP_TYPE.c_str(), "only support x1/x2/bias fp16/bf16"),
            return false);
        FUSION_PASS_CHECK(!((gama_dtype == beta_dtype) && (gama_dtype == DT_FLOAT)),
            OP_LOGW(FUSION_OP_TYPE.c_str(), "only support gamma/beta fp32"),
            return false);
    }

    //检查layernorm的attr
    bool GetLNV4BeginNormAxis(GNode layer_norm_node, int& begin_norm_axis)
    {
        TensorDesc layer_norm_input0;
        layer_norm_node.GetInputDesc(0,layer_norm_input0);
        auto input_shape = layer_norm_input0.GetOriginShape();
        const int32_t input_rank = input_shape.GetDimNum();

        TensorDesc layer_norm_input1;
        layer_norm_node.GetInputDesc(1,layer_norm_input1);
        auto input_norm_shape = layer_norm_input1.GetOriginShape();
        const int32_t norm_dim = input_norm_shape.GetDimNum() == 0 ? 1 : input_norm_shape.GetDim(0);
        FUSION_PASS_CHECK(norm_dim <= 0,
            OP_LOGW(FUSION_OP_TYPE.c_str(), "normalized_shape can not be -1, but got %s!", input_norm_shape.ToString.c_str()),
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
            FUSION_PASS_CHECK(GetLNV4BeginNormAxis(layer_norm_node, begin_norm_axis),
            OP_LOGI(FUSION_OP_TYPE.c_str(), "GetLNV4BeginNormAxis return not change"),
            return false);
        } else {
            layer_norm_node.GetAttr("begin_norm_axis", begin_norm_axis);
        }
        TensorDesc tensor_desc;
        add2_node.node.GetInputDesc(add2_node.index,tensor_desc);
        int x1_last_dim = static_cast<int>(tensor_desc.GetShape().GetDimNum()) - 1;
        bool is_axis_last_dim = (begin_norm_axis == -1) || (begin_norm_axis == x1_last_dim);
        FUSION_PASS_CHECK(!is_axis_last_dim,
            OP_LOGI(FUSION_OP_TYPE.c_str(), "begin_norm_axis must be -1 or last axis, not change"),
            return false);
        return true;
    }

    //检查平台
    bool CheckPlatform(bool is_lnv4)
    {
        PlatformInfo platform_info;
        OptionalInfo optional_info;
        FUSION_PASS_CHECK(PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
            OP_LOGW(FUSION_OP_TYPE.c_str(), "Get platform_info failed."),
            return false);
        const string soc = optional_info.soc_version;
        bool is_platform910_93 = platform_info.str_info.short_soc_version == "Ascend910_93";
        bool is_platform910_95 = platform_info.str_info.short_soc_version == "Ascend910_95";
        OP_LOGI(FUSION_OP_TYPE.c_str(), "Platform short soc: %s", platform_info.str_info.short_soc_version.c_str);
        FUSION_PASS_CHECK(!is_platform910_93 && !is_platform910_95,
            OP_LOGW(FUSION_OP_TYPE.c_str(), "Platform short soc is not support"),
            return false);
        FUSION_PASS_CHECK(!is_platform910_95 && is_lnv4,
            OP_LOGW(FUSION_OP_TYPE.c_str(), "LayerNorm only work on 910_95"),
            return false);
        return true;
    }

    //检查所有节点非空
    bool CheckAllNodeNotNull(std::vector<NodeIo> input_nodes)
    {
        for (const auto& input_node : input_nodes) {
            FUSION_PASS_CHECK(&input_node.node == nullptr,
                OP_LOGW(FUSION_OP_TYPE.c_str(), "node not null."),
                return false);
        }
        return true;
    }

    bool GetLayerNormIsV4(GNode* layer_norm_node_ptr)
    {
        AscendString layer_norm_name;
        layer_norm_node_ptr->GetName(layer_norm_name);
        if (layer_norm_name == "LayerNormV4") {
            return true;
        }
        return false;
    }

    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override
    {
        //获取所有的boundary_node:add1\add2\layernorm 用来检查输入的shape\dtype
        //subgraph_inputs:x1,x2,gama,beta,bias
        //input_nodes:add2,add1,layernorm,layernorm,add1
        std::vector<SubgraphInput> subgraph_inputs;
        match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
        std::vector<NodeIo> input_nodes;
        for (const auto& subgraph_input : subgraph_inputs) {
            auto boundary_node = subgraph_input.GetAllInputs().at(0);
            input_nodes.emplace_back(boundary_node);
        }

        if (!CheckAllNodeNotNull(input_nodes)) {
            return false;
        }

        //获取所有input tensor 的shape和dtype
        TensorDesc x1_desc;
        input_nodes[0].node.GetInputDesc(input_nodes[0].index, x1_desc);
        Shape x1_shape = x1_desc.GetShape();
        DataType x1_type = x1_desc.GetDataType();

        TensorDesc x2_desc;
        input_nodes[1].node.GetInputDesc(input_nodes[1].index, x2_desc);
        Shape x2_shape = x2_desc.GetShape();
        DataType x2_type = x2_desc.GetDataType();

        TensorDesc gama_desc;
        input_nodes[2].node.GetInputDesc(input_nodes[2].index, gama_desc);
        Shape gama_shape = gama_desc.GetShape();
        DataType gama_type = gama_desc.GetDataType();

        TensorDesc beta_desc;
        input_nodes[3].node.GetInputDesc(input_nodes[3].index, beta_desc);
        Shape beta_shape = beta_desc.GetShape();
        DataType beta_type = beta_desc.GetDataType();

        TensorDesc bias_desc;
        input_nodes[4].node.GetInputDesc(input_nodes[4].index, bias_desc);
        Shape bias_shape = bias_desc.GetShape();
        DataType bias_type = bias_desc.GetDataType();

        //is_lnv4 赋初值
        auto layer_norm_node_ptr = &subgraph_inputs.at(2).GetAllInputs().at(0).node;
        bool is_lnv4 = GetLayerNormIsV4(layer_norm_node_ptr);

        //Check
        if (CheckPlatform(is_lnv4))
        {
            return false;
        }
        if (!ChaeckAllAttr(subgraph_inputs, is_lnv4)) {
            return false;
        }
        if (!CheckAllInputShape(x1_shape,x2_shape,gama_shape,beta_shape,bias_shape, is_lnv4)) {
            return false;
        }
        if (!CheckAllInputDtype(x1_type,x2_type,gama_type,beta_type,bias_type)) {
            return false;
        }
        return true;
    }

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult> &match_result) override
    {
        std::cout<<"Define Replacement for AddLayerNormPass"<<std::endl;
        auto replace_graph_builder = es::EsGraphBuilder("replacement");
        auto r_x1 = replace_graph_builder.CreateInput(0);
        auto r_x2 = replace_graph_builder.CreateInput(1);
        auto r_bias = replace_graph_builder.CreateInput(4);
        std::vector<SubgraphInput> subgraph_inputs;
        match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
        auto layer_norm_node_ptr = &subgraph_inputs.at(2).GetAllInputs().at(0).node;
        bool is_lnv4 = GetLayerNormIsV4(layer_norm_node_ptr);
        es::AddLayerNormOutput addlayernorm;
        TensorDesc gama_shape;
        TensorDesc beta_shape;
        bool is_need_gama = layer_norm_node_ptr->GetInputDesc(2,gama_shape);
        bool is_need_beta = layer_norm_node_ptr->GetInputDesc(3,beta_shape);
        if (is_lnv4) {
            TensorDesc normalized_shape;
            layer_norm_node_ptr->GetInputDesc(1,normalized_shape);
            Shape fill_shape = normalized_shape.GetOriginShape();
            es::EsTensorHolder r_gama;
            es::EsTensorHolder r_beta;
            if (is_need_gama) {
                std::cout<<"gamma need fill"<<std::endl;
                std::vector<float32_t> fill_gama_value(fill_shape.GetShapeSize(),1.0);
                r_gama = replace_graph_builder.CreateConst(fill_gama_value, fill_shape.GetDims());
            }
            if (is_need_beta) {
                std::cout<<"beta need fill"<<std::endl;
                std::vector<float32_t> fill_beta_value(fill_shape.GetShapeSize(),0.0);
                r_beta = replace_graph_builder.CreateConst(fill_beta_value, fill_shape.GetDims());
            }
            addlayernorm = es::AddLayerNorm(r_x1, r_x2, r_gama, r_beta, r_bias);
        } else {
            auto r_gama = replace_graph_builder.CreateInput(2);
            auto r_beta = replace_graph_builder.CreateInput(3);
            addlayernorm = es::AddLayerNorm(r_x1, r_x2, r_gama, r_beta, r_bias);
        }
        std::unique_ptr<Graph> replaceGraph = replace_graph_builder.Build({addlayernorm.y, addlayernorm.mean, addlayernorm.rstd});
        //填充shape
        std::vector<Shape> input_shapes;
        for (const auto& subgraph_input : subgraph_inputs) {
            auto match_node = subgraph_input.GetAllInputs().at(0);
            TensorDesc tensor_desc;
            match_node.node.GetInputDesc(match_node.index, tensor_desc);
            input_shapes.emplace_back(tensor_desc.GetShape());
        }
        GeUtils::InferShape(*replaceGraph,input_shapes);
        return std::move(replaceGraph);
    }
};
REG_FUSION_PASS(AddLayerNormPass).Stage(CustomPassStage::kBeforeInferShape);