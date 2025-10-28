/*
* This program is free software, you can redistribute it and/or modify.
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform//platform_info.h"
#include "ge/es_graph_builder.h"
#include "../../../op_graph/fusion_pass/build/generated_ops/es_all_ops.h"
#include "ge/ge_utils.h"
#include "../../../op_graph/fusion_pass/add_layer_norm_fusion_pass.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/register_custom_pass.h"
#include "register/custom_pass_context_impl.h"



using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;

class AddLayerNormFusionPass : public testing::Test {
protected:
   static void SetUpTestCase()
   {
       std::cout << "AddLayerNormFusionPass SetUp" << std::endl;
   }

   static void TearDownTestCase()
   {
       std::cout << "AddLayerNormFusionPass TearDown" << std::endl;
   }
};

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_93_fp_OK)
{
    std::cout << "AddLayerNormFusionPass 1" << std::endl;
    PlatformInfo platform_info;
    OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910_93";
    platform_info.str_info.short_soc_version = "Ascend910_93";
   // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    std::vector<int64_t> dims_x{1, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV3(cast1,gama,beta);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    graph_builder.SetOutput(cast2,0);
    graph_builder.SetOutput(layernorm.mean,1);
    graph_builder.SetOutput(layernorm.rstd,2);

    std::shared_ptr<Graph> graph = graph_builder.Build({layernorm.y, layernorm.mean, layernorm.rstd});

    // vector input_shapes{shape_x,shape_x,shape_bias_gamma,shape_bias_gamma,shape_bias_gamma};
    // Status ret = GeUtils::InferShape(*graph,input_shapes);
    // EXPECT_EQ(ret, SUCCESS);
    CustomPassContext pass_context;
    AddLayerNormPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString name;
        node.GetName(name);
        if (name== "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);

}

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_93_bf16_OK) {
    std::cout << "AddLayerNormFusionPass 1" << std::endl;
    PlatformInfo platform_info;
    OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910_93";
    platform_info.str_info.short_soc_version = "Ascend910_93";
   // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    std::vector<int64_t> dims_x{2, 8, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{2, 256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_BF16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_BF16,FORMAT_ND,shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4,"bias",DT_BF16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV3(cast1,gama,beta);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    graph_builder.SetOutput(cast2,0);
    graph_builder.SetOutput(layernorm.mean,1);
    graph_builder.SetOutput(layernorm.rstd,2);

    std::shared_ptr<Graph> graph = graph_builder.Build({layernorm.y, layernorm.mean, layernorm.rstd});

    // vector input_shapes{shape_x,shape_x,shape_bias_gamma,shape_bias_gamma,shape_bias_gamma};
    // Status ret = GeUtils::InferShape(*graph,input_shapes);
    // EXPECT_EQ(ret, SUCCESS);
    CustomPassContext pass_context;
    AddLayerNormPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString name;
        node.GetName(name);
        if (name== "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_95_fp_OK) {
  std::cout << "AddLayerNormFusionPass 1" << std::endl;
    PlatformInfo platform_info;
    OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910_95";
    platform_info.str_info.short_soc_version = "Ascend910_95";
   // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    std::vector<int64_t> dims_x{1, 128, 1024};
    std::vector<int64_t> dims_gamma{1024};
    std::vector<int64_t> dims_bias{64, 1024};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV3(cast1,gama,beta);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    graph_builder.SetOutput(cast2,0);
    graph_builder.SetOutput(layernorm.mean,1);
    graph_builder.SetOutput(layernorm.rstd,2);

    std::shared_ptr<Graph> graph = graph_builder.Build({layernorm.y, layernorm.mean, layernorm.rstd});

    // vector input_shapes{shape_x,shape_x,shape_bias_gamma,shape_bias_gamma,shape_bias_gamma};
    // Status ret = GeUtils::InferShape(*graph,input_shapes);
    // EXPECT_EQ(ret, SUCCESS);
    CustomPassContext pass_context;
    AddLayerNormPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString name;
        node.GetName(name);
        if (name== "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_xLastDimNotEqualBias_Fail) {
  std::cout << "AddLayerNormFusionPass 1" << std::endl;
    PlatformInfo platform_info;
    OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910_93";
    platform_info.str_info.short_soc_version = "Ascend910_93";
   // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    std::vector<int64_t> dims_x{1, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{128};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV3(cast1,gama,beta);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    graph_builder.SetOutput(cast2,0);
    graph_builder.SetOutput(layernorm.mean,1);
    graph_builder.SetOutput(layernorm.rstd,2);

    std::shared_ptr<Graph> graph = graph_builder.Build({layernorm.y, layernorm.mean, layernorm.rstd});

    // vector input_shapes{shape_x,shape_x,shape_bias_gamma,shape_bias_gamma,shape_bias_gamma};
    // Status ret = GeUtils::InferShape(*graph,input_shapes);
    // EXPECT_EQ(ret, SUCCESS);
    CustomPassContext pass_context;
    AddLayerNormPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString name;
        node.GetName(name);
        if (name== "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_xDTypeAndBiasDTypeNotSame_Fail) {
  std::cout << "AddLayerNormFusionPass 1" << std::endl;
    PlatformInfo platform_info;
    OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910_93";
    platform_info.str_info.short_soc_version = "Ascend910_93";
   // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    std::vector<int64_t> dims_x{1, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4,"bias",DT_BF16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV3(cast1,gama,beta);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    graph_builder.SetOutput(cast2,0);
    graph_builder.SetOutput(layernorm.mean,1);
    graph_builder.SetOutput(layernorm.rstd,2);

    std::shared_ptr<Graph> graph = graph_builder.Build({layernorm.y, layernorm.mean, layernorm.rstd});

    // vector input_shapes{shape_x,shape_x,shape_bias_gamma,shape_bias_gamma,shape_bias_gamma};
    // Status ret = GeUtils::InferShape(*graph,input_shapes);
    // EXPECT_EQ(ret, SUCCESS);
    CustomPassContext pass_context;
    AddLayerNormPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString name;
        node.GetName(name);
        if (name== "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_x1DTypeAndx2DTypeNotSame_Fail) {
  std::cout << "AddLayerNormFusionPass 1" << std::endl;
    PlatformInfo platform_info;
    OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910_93";
    platform_info.str_info.short_soc_version = "Ascend910_93";
   // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    std::vector<int64_t> dims_x{1, 2, 128, 128};
    std::vector<int64_t> dims_gamma{128};
    std::vector<int64_t> dims_bias{2, 128};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_BF16,FORMAT_ND,shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV3(cast1,gama,beta);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    graph_builder.SetOutput(cast2,0);
    graph_builder.SetOutput(layernorm.mean,1);
    graph_builder.SetOutput(layernorm.rstd,2);

    std::shared_ptr<Graph> graph = graph_builder.Build({layernorm.y, layernorm.mean, layernorm.rstd});

    // vector input_shapes{shape_x,shape_x,shape_bias_gamma,shape_bias_gamma,shape_bias_gamma};
    // Status ret = GeUtils::InferShape(*graph,input_shapes);
    // EXPECT_EQ(ret, SUCCESS);
    CustomPassContext pass_context;
    AddLayerNormPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString name;
        node.GetName(name);
        if (name== "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_GammaDTypeNotfp32_Fail) {
  std::cout << "AddLayerNormFusionPass 1" << std::endl;
    PlatformInfo platform_info;
    OptionalInfo opti_compilation_info;
    platform_info.soc_info.ai_core_cnt = 40;
    opti_compilation_info.soc_version = "Ascend910_93";
    platform_info.str_info.short_soc_version = "Ascend910_93";
   // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    std::vector<int64_t> dims_x{1, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2,"gamma",DT_FLOAT16,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT16,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV3(cast1,gama,beta);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    graph_builder.SetOutput(cast2,0);
    graph_builder.SetOutput(layernorm.mean,1);
    graph_builder.SetOutput(layernorm.rstd,2);

    std::shared_ptr<Graph> graph = graph_builder.Build({layernorm.y, layernorm.mean, layernorm.rstd});

    // vector input_shapes{shape_x,shape_x,shape_bias_gamma,shape_bias_gamma,shape_bias_gamma};
    // Status ret = GeUtils::InferShape(*graph,input_shapes);
    // EXPECT_EQ(ret, SUCCESS);
    CustomPassContext pass_context;
    AddLayerNormPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString name;
        node.GetName(name);
        if (name== "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}