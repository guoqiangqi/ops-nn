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
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"
#include "ge/es_graph_builder.h"
#include "../../../op_graph/fusion_pass/build/generated_ops/es_all_ops.h"
#include "ge/ge_utils.h"
#include "../../../op_graph/fusion_pass/add_layer_norm_fusion_pass.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/register_custom_pass.h"
//#include "register/custom_pass_context_impl.h"



using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;

class AddLayerNormFusionPass : public testing::Test {
protected:
   static void SetUpTestCase()
   {
       setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", true);
       setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", true);
       std::cout << "AddLayerNormFusionPass SetUp" << std::endl;
       // // set version
       fe::PlatformInfo platformInfo;
       fe::OptionalInfo optiCompilationInfo;
       platformInfo.soc_info.ai_core_cnt = 64;
       platformInfo.str_info.short_soc_version = "Ascend910_93";
       optiCompilationInfo.soc_version = "Ascend910_93";
       fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
       fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
   }

   static void TearDownTestCase()
   {
       std::cout << "AddLayerNormFusionPass TearDown" << std::endl;
   }
};

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_93_fp_OK)
{
    std::cout << "AddLayerNormFusionPass Test 1" << std::endl;
    // PlatformInfo platform_info;
    // OptionalInfo optional_info;
    // optional_info.soc_version = "Ascend910_93";
    // platform_info.str_info.short_soc_version = "Ascend910_93";
    // PlatformInfoManager::Instance().SetOptionalCompilationInfo(optional_info);

    /*fe::PlatFormInfos platform_infos;
    OptionalInfos opti_compilation_info;
    //platform_infos.soc_info.ai_core_cnt = 40;
    opti_compilation_info.SetSocVersion("Ascend910_93");
    //platform_infos.str_info.short_soc_version = "Ascend910_93";
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);
    fe::PlatformInfoManager::Instance().UpdatePlatformInfos("Ascend910_93", platform_infos);
   // std::cout<<"platform_infos: "<<platform_infos.str_info.short_soc_version<<std::endl;*/




    std::vector<int64_t> dims_x{1, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);
    //std::vector<Shape> input_shapes{shape_x,shape_x,shape_gamma,shape_gamma,shape_bias};

    dlog_setlevel(-1, 0, 0);
    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());

    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNorm(cast1,gama,beta,2, 0, 1e-5);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //gama
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_FLOAT);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //beta
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);


    cout<<"____Strat BuildGraph______"<<endl;

    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.variance});

    //GeUtils::InferShape(*graph, input_shapes);

    if (graph == nullptr) {
        cout<<"graph is null"<< std::endl;
    }
    //std::ofstream ofs("graphForTest1.txt");
    graph->DumpToFile(Graph::DumpFormat::kOnnx,"graphForTest1");

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    if (pass_contex == nullptr) {
        cout<<"Pass context is null"<<endl;
    }
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);
    cout<<"_________After Run_____"<<endl;
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        //node.GetName(name);
        node.GetType(type);
        std::cout<<"GName"<<type.GetString()<<std::endl;
        if (type == "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);

}

TEST_F(AddLayerNormFusionPass, add_layer_normV3_fusion_93_bf16_OK) {
    std::cout << "AddLayerNormFusionPass Test 2" << std::endl;
    // PlatformInfo platform_info;
    // OptionalInfo opti_compilation_info;
    // platform_info.soc_info.ai_core_cnt = 40;
    // opti_compilation_info.soc_version = "Ascend910_93";
    // platform_info.str_info.short_soc_version = "Ascend910_93";
    // PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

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
    auto layernorm = es::LayerNormV3(cast1,gama,beta,-1 ,0 ,1e-5);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_BF16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_BF16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_BF16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //gama
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_FLOAT);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //beta
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);

    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.rstd});

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_95_fp_OK) {
  std::cout << "AddLayerNormFusionPass Test 3" << std::endl;
    // PlatformInfo platform_info;
    // OptionalInfo opti_compilation_info;
    // platform_info.soc_info.ai_core_cnt = 40;
    // opti_compilation_info.soc_version = "Ascend910_95";
    // platform_info.str_info.short_soc_version = "Ascend910_95";
    // PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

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
    auto normalized_shape = graph_builder.CreateInput(5, "normalized_shape",DT_INT32,FORMAT_ND,shape_gamma.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNorm(cast1, gama, beta, -1,0,1e-5);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //gama
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_FLOAT);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //beta
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);


    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.variance});

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_normV4_fusion_95_fp_OK) {
  std::cout << "AddLayerNormFusionPass Test 4" << std::endl;
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_95";
    optiCompilationInfo.soc_version = "Ascend910_95";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{1, 128, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{2, 256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());
    auto normalized_shape = graph_builder.CreateInput(5, "normalized_shape",DT_INT32,FORMAT_ND,shape_gamma.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV4(cast1, normalized_shape, gama, beta);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //normalize_shape
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_INT32);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //gama
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);
    //beta
    TensorDesc layernorm_input_3_desc;
    layernorm.y.GetProducer()->GetInputDesc(3, layernorm_input_3_desc);
    layernorm_input_3_desc.SetDataType(DT_FLOAT);
    layernorm_input_3_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(3, layernorm_input_3_desc);


    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.rstd});

    graph->DumpToFile(Graph::DumpFormat::kOnnx,"graphBeforTestForTest4");

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);

    graph->DumpToFile(Graph::DumpFormat::kOnnx,"graphAfterPassForTest4");
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_normV4_fusion_95_fp_noBeta_OK) {
  std::cout << "AddLayerNormFusionPass Test 5" << std::endl;
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_95";
    optiCompilationInfo.soc_version = "Ascend910_95";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{16, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto normalized_shape = graph_builder.CreateInput(3, "normalized_shape",DT_INT32,FORMAT_ND,shape_gamma.GetDims());
    auto gama = graph_builder.CreateInput(4,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    //auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(2,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV4(cast1, normalized_shape,gama);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);
    if (layernorm.rstd.GetProducer() == nullptr) {
        std::cout<<"layernorm is null"<<std::endl;
    }
    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //normalize_shape
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_INT32);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //gama
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);

    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.rstd});
    if (graph == nullptr) {
        std::cout<<"graph is null"<<std::endl;
    }
    graph->DumpToFile(Graph::DumpFormat::kOnnx,"graphwithoutbetaForTest5");

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);

    graph->DumpToFile(Graph::DumpFormat::kOnnx,"graphAfterPassForTest4");
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_normV4_fusion_95_fp_noGammaBeta_OK) {
  std::cout << "AddLayerNormFusionPass Test 6" << std::endl;
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_95";
    optiCompilationInfo.soc_version = "Ascend910_95";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{16, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto normalized_shape = graph_builder.CreateInput(3, "normalized_shape",DT_INT32,FORMAT_ND,shape_gamma.GetDims());
    //auto gama = graph_builder.CreateInput(4,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    //auto beta = graph_builder.CreateInput(3,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(2,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV4(cast1, normalized_shape);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);
    if (layernorm.rstd.GetProducer() == nullptr) {
        std::cout<<"layernorm is null"<<std::endl;
    }
    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //normalize_shape
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_INT32);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);

    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.rstd});
    if (graph == nullptr) {
        std::cout<<"graph is null"<<std::endl;
    }
    graph->DumpToFile(Graph::DumpFormat::kOnnx,"graphwithoutbetaForTest5");

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);

    graph->DumpToFile(Graph::DumpFormat::kOnnx,"graphAfterPassForTest4");
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_normV4_fusion_95_fp_noGamma_OK) {
  std::cout << "AddLayerNormFusionPass Test 7" << std::endl;
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_95";
    optiCompilationInfo.soc_version = "Ascend910_95";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{16, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0,"x1",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1,"x2",DT_FLOAT16,FORMAT_ND,shape_x.GetDims());
    auto normalized_shape = graph_builder.CreateInput(3, "normalized_shape",DT_INT32,FORMAT_ND,shape_gamma.GetDims());
    //auto gama = graph_builder.CreateInput(4,"gamma",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(4,"beta",DT_FLOAT,FORMAT_ND,shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(2,"bias",DT_FLOAT16,FORMAT_ND,shape_bias.GetDims());
    auto add1 = es::Add(x2,bias);
    auto add2 = es::Add(x1,add1);
    auto cast1 = es::Cast(add2,DT_FLOAT);
    auto layernorm = es::LayerNormV4(cast1, normalized_shape, nullptr, beta);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);
    if (layernorm.rstd.GetProducer() == nullptr) {
        std::cout<<"layernorm is null"<<std::endl;
    }
    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //normalize_shape
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_INT32);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);

    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.rstd});
    if (graph == nullptr) {
        std::cout<<"graph is null"<<std::endl;
    }
    graph->DumpToFile(Graph::DumpFormat::kOnnx,"graphwithoutbetaForTest5");

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);

    graph->DumpToFile(Graph::DumpFormat::kOnnx,"graphAfterPassForTest4");
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, add_layer_normV3_fusion_xLastDimNotEqualBias_Fail) {
  std::cout << "AddLayerNormFusionPass Test 7" << std::endl;
    // PlatformInfo platform_info;
    // OptionalInfo opti_compilation_info;
    // platform_info.soc_info.ai_core_cnt = 40;
    // opti_compilation_info.soc_version = "Ascend910_93";
    // platform_info.str_info.short_soc_version = "Ascend910_93";
    // PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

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
    auto layernorm = es::LayerNormV3(cast1,gama,beta, 2, 0, 1e-5);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //gama
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_FLOAT);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //beta
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);

    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.rstd});

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(AddLayerNormFusionPass, add_layer_normV3_fusion_xDTypeAndBiasDTypeNotSame_Fail)
{
    std::cout << "AddLayerNormFusionPass Test 8" << std::endl;
    // PlatformInfo platform_info;
    // OptionalInfo opti_compilation_info;
    // platform_info.soc_info.ai_core_cnt = 40;
    // opti_compilation_info.soc_version = "Ascend910_93";
    // platform_info.str_info.short_soc_version = "Ascend910_93";
    // // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
    // PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

    std::vector<int64_t> dims_x{1, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{256};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape_x.GetDims());
    auto gama = graph_builder.CreateInput(2, "gamma", DT_FLOAT, FORMAT_ND, shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3, "beta", DT_FLOAT, FORMAT_ND, shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4, "bias", DT_BF16, FORMAT_ND, shape_bias.GetDims());
    auto add1 = es::Add(x2, bias);
    auto add2 = es::Add(x1, add1);
    auto cast1 = es::Cast(add2, DT_FLOAT);
    auto layernorm = es::LayerNormV3(cast1, gama, beta, -1, 0, 1e-5);
    auto cast2 = es::Cast(layernorm.y, DT_FLOAT16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_BF16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //gama
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_FLOAT);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //beta
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);

    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.rstd});

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_x1DTypeAndx2DTypeNotSame_Fail) {
  std::cout << "AddLayerNormFusionPass Test 9" << std::endl;
   //  PlatformInfo platform_info;
   //  OptionalInfo opti_compilation_info;
   //  platform_info.soc_info.ai_core_cnt = 40;
   //  opti_compilation_info.soc_version = "Ascend910_93";
   //  platform_info.str_info.short_soc_version = "Ascend910_93";
   // // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
   //  PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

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
    auto layernorm = es::LayerNorm(cast1,gama,beta, 3, 0, 1e-5);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_BF16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //gama
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_FLOAT);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //beta
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);

    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.variance});

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(AddLayerNormFusionPass, add_layer_norm_fusion_GammaDTypeNotfp32_Fail) {
  std::cout << "AddLayerNormFusionPass Test 10" << std::endl;
   //  PlatformInfo platform_info;
   //  OptionalInfo opti_compilation_info;
   //  platform_info.soc_info.ai_core_cnt = 40;
   //  opti_compilation_info.soc_version = "Ascend910_93";
   //  platform_info.str_info.short_soc_version = "Ascend910_93";
   // // PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platform_info;
   //  PlatformInfoManager::Instance().SetOptionalCompilationInfo(opti_compilation_info);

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
    auto layernorm = es::LayerNorm(cast1,gama,beta, 2, 0, 1e-5);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //gama
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_FLOAT16);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //beta
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT16);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);

    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.variance});

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}


//场景2
TEST_F(AddLayerNormFusionPass, for2_add_layer_norm_fusion_95_fp_OK) {
  std::cout << "AddLayerNormFusionPass Test 11 " << std::endl;
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_95";
    optiCompilationInfo.soc_version = "Ascend910_95";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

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
    auto add3 = es::Add(cast1,cast1);
    auto layernorm = es::LayerNorm(cast1, gama, beta, -1,0,1e-5);
    auto cast2 = es::Cast(layernorm.y,DT_FLOAT16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_FLOAT16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_FLOAT16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_FLOAT16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //gama
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_FLOAT);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //beta
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);
    //


    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.variance, add3});

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        std::cout<<"GName"<<type.GetString()<<std::endl;
        if (type == "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}

TEST_F(AddLayerNormFusionPass, for2_add_layer_normV3_fusion_93_bf_OK) {
  std::cout << "AddLayerNormFusionPass Test 12 " << std::endl;
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_93";
    optiCompilationInfo.soc_version = "Ascend910_93";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{1, 128, 1024};
    std::vector<int64_t> dims_gamma{1024};
    std::vector<int64_t> dims_bias{1024};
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
    auto add3 = es::Add(cast1,cast1);
    auto layernorm = es::LayerNormV3(cast1, gama, beta, -1,0,1e-5);
    auto cast2 = es::Cast(layernorm.y,DT_BF16);

    //x2
    TensorDesc add1_input_0_desc;
    add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
    add1_input_0_desc.SetDataType(DT_BF16);
    add1_input_0_desc.SetShape(shape_x);
    add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
    //bias
    TensorDesc add1_input_1_desc;
    add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
    add1_input_1_desc.SetDataType(DT_BF16);
    add1_input_1_desc.SetShape(shape_bias);
    add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
    //x1
    TensorDesc add2_input_0_desc;
    add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
    add2_input_0_desc.SetDataType(DT_BF16);
    add2_input_0_desc.SetShape(shape_x);
    add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
    //gama
    TensorDesc layernorm_input_1_desc;
    layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
    layernorm_input_1_desc.SetDataType(DT_FLOAT);
    layernorm_input_1_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
    //beta
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);
    //


    std::shared_ptr<Graph> graph = graph_builder.Build({cast2, layernorm.mean, layernorm.rstd, add3});

    auto pass_contex = CustomPassContext::CreateCustomPassContext();
    AddLayerNormPass pass;
    Status status = pass.Run(graph, *pass_contex);
    EXPECT_EQ(status, SUCCESS);

    bool findAddLayerNorm = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        std::cout<<"GName"<<type.GetString()<<std::endl;
        if (type == "AddLayerNorm") {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
}